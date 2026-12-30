//! What the reports say of the kernels (rules 9.2 and 9.3).
use super::commit::{Fused, FusedKernel};
use super::groups::Groups;
use super::history::{computed, History, Refused};
use super::names::stacked_name;
use super::plan_table::{tiling, PlanTable};
use super::price::{Made, Prices};
use super::Check;
use crate::codegen::backend::Tiling;
use crate::codegen::ir::module::{Module, OpId, RegionId, Result, ValueId};
use crate::codegen::plan::Cost;
use indexmap::IndexSet;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// An entry of `kernels.json`.
#[derive(Serialize)]
pub struct KernelEntry {
    pub name: String,
    /// Whether it is in a branch of a `cond`.
    in_branch: bool,
    /// Its ops but the moves.
    pub ops: Vec<String>,
    #[serde(flatten)]
    pub plan: PlanTable,
    pub pred_ms: f64,
    pub dram_mb: f64,
    /// The time of the kernels that its last merge was held against.
    pub apart_ms: Option<f64>,
    refusals: Vec<RefusalEntry>,
    /// Why it is not one with the next kernel; None for the last one.
    pub merged_with_next: Option<String>,
}

/// Two sides that did not become one, each its ops joined by ` + `.
#[derive(Serialize)]
struct RefusalEntry {
    section: &'static str,
    first: String,
    second: String,
    check: String,
    detail: String,
}

/// The moves that the host does beside the kernels, as far as it copies anything.
#[derive(Default, Serialize)]
pub struct HostCopies {
    pub count: usize,
    pub pred_ms: f64,
    pub dram_mb: f64,
}

/// * `frequency`: in cycles a nanosecond.
pub fn host_copies(
    regions: &HashMap<RegionId, (Groups, History)>,
    prices: &Prices,
    frequency: f64,
) -> HostCopies {
    let costs = regions.values().flat_map(|(groups, _)| {
        let moves = groups.ops().iter().copied();
        let moves = moves.filter(|&op| groups.is_move(op) && groups.is_hosted(op));
        moves.map(|op| prices.copy(groups, op))
    });
    let costs: Vec<Cost> = costs.filter(|cost| cost.cycles > 0).collect();
    let count = costs.len();
    let total: Cost = costs.into_iter().sum();
    HostCopies {
        count,
        pred_ms: total.cycles as f64 / (frequency * 1e6),
        dram_mb: total.dram_bytes as f64 / 1e6,
    }
}

/// * `regions`: the kernels of each region, and what was not done there.
/// * `frequency`: in cycles a nanosecond.
pub fn kernel_entries(
    program: &Module,
    regions: &HashMap<RegionId, (Groups, History)>,
    fused: &Fused,
    frequency: f64,
) -> Result<Vec<KernelEntry>> {
    let main = program[program[program.body].operations[0]].regions[0];
    let stacked = stacked_names(program, &fused.kernels);
    let kernels = fused.kernels.iter().enumerate();
    let each = kernels.map(|(nth, kernel)| {
        let (groups, history) = &regions[&kernel.region];
        let refusals = Refusals {
            program,
            stacked: &stacked,
            history,
            own: computed(groups, kernel.kernel).into_iter().collect(),
        };
        let group = groups.group(kernel.kernel);
        let is_part = |made: &&(Vec<OpId>, i64)| made.0.iter().all(|op| group.contains(op));
        let apart = history.made.iter().rev().find(is_part);
        let milliseconds = |cycles: i64| cycles as f64 / (frequency * 1e6);
        let cost = kernel.made.planned.cost;
        let next = fused.kernels.get(nth + 1);
        Ok(KernelEntry {
            name: kernel.name.clone(),
            in_branch: kernel.region != main,
            ops: kernel.ops.clone(),
            plan: PlanTable::new(&kernel.made.planned, &kernel.names)?,
            pred_ms: milliseconds(cost.cycles),
            dram_mb: cost.dram_bytes as f64 / 1e6,
            apart_ms: apart.map(|&(_, cycles)| milliseconds(cycles)),
            refusals: refusals.entries(),
            merged_with_next: next.map(|next| {
                let (groups, _) = &regions[&next.region];
                refusals.against(computed(groups, next.kernel))
            }),
        })
    });
    each.collect()
}

/// What was refused a kernel.
struct Refusals<'a> {
    program: &'a Module,
    /// The names of the linears that are one now.
    stacked: &'a HashMap<OpId, String>,
    history: &'a History,
    /// Its ops that compute.
    own: HashSet<OpId>,
}

impl Refusals<'_> {
    fn entries(&self) -> Vec<RefusalEntry> {
        let name = |op: &OpId| self.stacked.get(op).unwrap_or(&self.program[*op].name);
        let names = |ops: &Vec<OpId>| {
            let names: IndexSet<&str> = ops.iter().map(|op| &**name(op)).collect();
            names.into_iter().collect::<Vec<_>>().join(" + ")
        };
        let is_own = |refused: &&Refused| {
            let mut sides = refused.first.iter().chain(&refused.second);
            sides.any(|op| self.own.contains(op))
        };
        let refused = self.history.refused.iter().filter(is_own);
        let entry = |refused: &Refused| RefusalEntry {
            section: match refused.why.check {
                Check::IterationSpace | Check::NotBuilt => "not_built",
                _ => "rejected",
            },
            first: names(&refused.first),
            second: names(&refused.second),
            check: refused.why.check.to_string(),
            detail: refused.why.detail.clone(),
        };
        refused.map(entry).collect()
    }

    /// The last refusal between the kernel and another one.
    fn against(&self, others: Vec<OpId>) -> String {
        let own = |ops: &[OpId]| ops.iter().any(|op| self.own.contains(op));
        let other = |ops: &[OpId]| ops.iter().any(|op| others.contains(op));
        let mut refused = self.history.refused.iter().rev();
        let last = refused.find(|Refused { first, second, .. }| {
            own(first) && other(second) || own(second) && other(first)
        });
        last.map_or("no: never paired".into(), |refused| {
            format!("no: {}: {}", refused.why.check, refused.why.detail)
        })
    }
}

/// A kernel as `decisions.json` has it, from which a replay makes it again.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Decision {
    pub anchor: String,
    pub members: Vec<Member>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack: Option<StackEntry>,
    pub tiling: Tiling,
}

/// An op of the program: its module, its op, and its place among those of both.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Member {
    /// For people.
    pub name: String,
    pub scope: Option<String>,
    pub target: String,
    pub index: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StackEntry {
    /// The places of its linears among the members, in the order of their features.
    pub linears: Vec<usize>,
    pub block: Option<i64>,
}

/// What `KernelEntry::ops` calls the linears that are one in a kernel.
fn stacked_names(program: &Module, kernels: &[FusedKernel]) -> HashMap<OpId, String> {
    let stacks = kernels
        .iter()
        .filter_map(|kernel| stacked(program, &kernel.made, &kernel.stood));
    let named = stacks.flat_map(|(linears, _)| {
        let name = linears.first().map(|&first| stacked_name(program, first));
        linears.into_iter().zip(std::iter::repeat(name))
    });
    named
        .filter_map(|(linear, name)| Some((linear, name?)))
        .collect()
}

/// The linears of the program that are one in a kernel, and how many features come by
/// turns.
///
/// * `stood`: as `FusedKernel` has it.
pub fn stacked(
    program: &Module,
    made: &Made,
    stood: &HashMap<String, ValueId>,
) -> Option<(Vec<OpId>, Option<i64>)> {
    let stack = made.stack.as_ref()?;
    let linear = |name: &String| program.maker(*stood.get(name)?);
    Some((
        stack.linears.iter().filter_map(linear).collect(),
        stack.block,
    ))
}

/// By op of a region, what a record calls it.
///
/// * `scopes`: as `super::Options` has them.
pub fn members(
    program: &Module,
    region: RegionId,
    scopes: &HashMap<String, Option<String>>,
) -> HashMap<OpId, Member> {
    let mut counts: HashMap<(Option<String>, String), usize> = HashMap::new();
    let ops = program[region].operations.iter();
    let member = |&op: &OpId| {
        let name = program[op].name.clone();
        let scope = scopes.get(&name).cloned().flatten();
        let target = program[op].target.to_string();
        let mut parts = target.split('.');
        let target = [parts.next(), parts.next()]
            .map(Option::unwrap_or_default)
            .join("::");
        let count = counts.entry((scope.clone(), target.clone())).or_default();
        let index = *count;
        *count += 1;
        let member = Member {
            name,
            scope,
            target,
            index,
        };
        (op, member)
    };
    ops.map(member).collect()
}

/// The kernels of the main program, without its branches.
pub fn decisions(
    program: &Module,
    region: RegionId,
    groups: &Groups,
    fused: &Fused,
    scopes: &HashMap<String, Option<String>>,
) -> Vec<Decision> {
    let members = members(program, region, scopes);
    let own = fused
        .kernels
        .iter()
        .filter(|kernel| kernel.region == region);
    let decision = |kernel: &FusedKernel| {
        let group = groups.group(kernel.kernel);
        let stack = stacked(program, &kernel.made, &kernel.stood);
        let place = |op: &OpId| group.iter().position(|member| member == op);
        Decision {
            anchor: kernel.name.clone(),
            members: group.iter().map(|op| members[op].clone()).collect(),
            stack: stack.map(|(linears, block)| StackEntry {
                linears: linears.iter().filter_map(place).collect(),
                block,
            }),
            tiling: tiling(&kernel.made.planned),
        }
    };
    own.map(decision).collect()
}
