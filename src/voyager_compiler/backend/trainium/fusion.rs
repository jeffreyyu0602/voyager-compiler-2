//! What Trainium decides about the kernels that fusion makes.
use super::cost::host;
use super::dialect::targets;
use super::hardware::Hardware;
use super::nki::dtype;
use super::planner::{self, Options};
use crate::codegen::backend::{Backend, PlanOptions, Planned};
use crate::codegen::ir::interpret::Dtypes;
use crate::codegen::ir::module::{Contents, Module, OpId, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::memory::Widths;
use crate::codegen::plan::Cost;
use crate::codegen::planning::refusal::{Refusal, RefusalKind};
use crate::codegen::planning::Units;

pub struct Trainium<'a> {
    pub hardware: &'a Hardware,
    pub widths: Widths,
}

impl Backend for Trainium<'_> {
    fn has_unit(&self, program: &Module, _: &Dtypes, op: OpId) -> Result<bool, Refusal> {
        has_engine(program, op, self.hardware)
    }

    /// The program writer calls PyTorch for them.
    fn cpu_has(&self, target: Target) -> bool {
        target.to_string().starts_with("aten.") && target.schema().out.is_some()
    }

    /// Every value can be stored and loaded again.
    fn must_share(&self, _: &Module, _: &Dtypes) -> Vec<Vec<OpId>> {
        vec![]
    }

    /// A softmax folds a row of its partition.
    fn runs_along_last(&self, target: Target) -> bool {
        [ops::SOFTMAX, ops::LOG_SOFTMAX_].contains(&target)
    }

    /// One matrix op a kernel, and some ops alone: a gather, a `block_gemm`, an attention, a
    /// pool.
    fn may_share(&self, trial: &Module, kernel: OpId) -> Result<(), Refusal> {
        let own = targets();
        let body = trial[trial[kernel].regions[0]].operations.iter();
        let is_op = |op: &&OpId| {
            let moves = matches!(trial.move_of(&trial[**op]), Ok(Some(_)));
            !moves && ![ops::YIELD, ops::CAT].contains(&trial[**op].target)
        };
        let computed: Vec<Target> = body.filter(is_op).map(|&op| trial[op].target).collect();
        let is_alone = |op: &&Target| {
            let is_schedule = [
                own.sdpa,
                own.sdpa_forward,
                own.block_gemm,
                ops::ATTENTION_BACKWARD,
            ]
            .contains(op);
            is_schedule || op.is_pool() || ops::GATHERS.contains(op)
        };
        if let Some(alone) = computed
            .iter()
            .find(is_alone)
            .filter(|_| computed.len() > 1)
        {
            return Err(Refusal::limit(format!("{alone} is a kernel alone")));
        }
        // One matrix adds up the groups of all group norms of a kernel.
        let inside = &trial[trial[kernel].regions[0]].operations;
        let mut norms = inside
            .iter()
            .filter(|&&op| trial[op].target == ops::GROUP_NORM);
        let groups = |op: &OpId| -> Option<(i64, i64)> {
            let channels = trial.shape(trial[*op].results[0])[1];
            Some((channels, trial[*op].arg("num_groups").ok()?))
        };
        let first = norms.next().and_then(groups);
        if norms.any(|op| groups(op) != first) {
            return Err(Refusal::unbuilt("two group norms of different groups"));
        }
        let has_maps = computed.iter().any(|op| planner::MAPS.contains(op));
        if has_maps && computed.contains(&own.matmul) {
            return Err(Refusal::limit(
                "a GEMM beside maps, whose channels count the rows",
            ));
        }
        let is_matrix_op = |op: &&Target| [own.matmul, own.conv2d].contains(op);
        match computed.iter().filter(is_matrix_op).count() {
            0 | 1 => Ok(()),
            _ => Err(Refusal::limit("two matrix ops")),
        }
    }

    /// That an instruction can hold it as a number, whichever that is, and that the mask of an
    /// attention hides nothing.
    fn known_of(&self, program: &Module, _: OpId, value: ValueId) -> Option<Contents> {
        match program.contents(value)? {
            Contents::Fill(_) | Contents::CountsFrom(_) if count(program, value) == 1 => {
                Some(Contents::Fill(1.))
            }
            Contents::Finite => Some(Contents::Finite),
            _ => None,
        }
    }

    fn plan(
        &self,
        trial: &Module,
        dtypes: &Dtypes,
        options: &PlanOptions,
    ) -> Result<Planned, Refusal> {
        let options = Options {
            bytes_a_cycle: options.bytes_a_cycle,
            tile: options.tile.clone(),
        };
        let (found, reasons) = planner::plan(trial, dtypes, &self.widths, self.hardware, &options);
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

    /// The rows of one matmul.
    fn block(&self) -> i64 {
        self.hardware.partitions
    }

    fn host_cost(&self, program: &Module, op: OpId, computed: &[ValueId]) -> Cost {
        host::price(program, &self.widths, op, computed, self.hardware)
    }
}

/// Whether an engine computes an op. Scalars are the host's, and what NKI has no dtype for, as
/// float64. An op that cannot be read is an error, not one that no engine computes.
pub fn has_engine(program: &Module, op: OpId, hardware: &Hardware) -> Result<bool, Refusal> {
    let (operation, own) = (&program[op], targets());
    let is_alone = [
        own.sdpa,
        own.sdpa_forward,
        own.block_gemm,
        ops::ATTENTION_BACKWARD,
    ]
    .contains(&operation.target);
    let read = operation.all_input_values();
    let mut values = operation.results.iter().chain(&read);
    let is_scalar = !values.clone().any(|&value| count(program, value) > 1);
    let has_dtypes = values.all(|&value| {
        let own = program[value].typ.dtype();
        own.is_none_or(|own| dtype(own).is_ok())
    });
    if is_scalar || !has_dtypes || is_alone {
        return Ok(!is_scalar && has_dtypes);
    }
    match hardware.check(program, op) {
        Err(why) if why.kind == RefusalKind::Invalid => Err(why),
        checked => Ok(checked.is_ok()),
    }
}

fn count(program: &Module, value: ValueId) -> i64 {
    program.shape(value).iter().product()
}
