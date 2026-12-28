//! What was tried and not done, for the reports.
use super::groups::{Group, Groups, KernelId};
use super::merges::Candidate;
use super::price::{Change, Prices};
use super::Refusal;
use crate::codegen::ir::module::OpId;
use indexmap::IndexSet;

#[derive(Default)]
pub struct History {
    /// In the order they were tried.
    pub refused: IndexSet<Refused>,
    /// By kernel that was made of others: its ops, and the cycles of what it was held
    /// against, its kernels apart.
    pub made: Vec<(Group, i64)>,
    pub warnings: Vec<String>,
}

/// Two sides that did not become one kernel, each by its ops that compute.
#[derive(PartialEq, Eq, Hash)]
pub struct Refused {
    pub first: Vec<OpId>,
    pub second: Vec<OpId>,
    pub why: Refusal,
}

impl History {
    /// Notes why a candidate is not made.
    pub fn refuse(&mut self, groups: &Groups, candidate: &Candidate, why: Refusal) {
        let first = candidate.copied.or(candidate.kernels.first().copied());
        let Some(first) = first else {
            return;
        };
        let others = candidate.kernels.iter().filter(|&&kernel| kernel != first);
        self.refused.insert(Refused {
            first: computed(groups, first),
            second: others
                .flat_map(|&kernel| computed(groups, kernel))
                .collect(),
            why,
        });
    }
}

impl History {
    /// Notes why the moves that the CPU does ahead of a kernel and behind it are none of
    /// its loads' and stores'.
    pub fn note_moves(&mut self, groups: &Groups, prices: &Prices) {
        for kernel in groups.kernels() {
            let read = groups.reads(kernel).into_iter();
            let ahead = read.filter_map(|value| groups.moves_ahead(value).first().copied());
            let given = groups.gives(kernel).into_iter();
            let behind = given.flat_map(|value| groups.copies_behind(value));
            for op in ahead.chain(behind) {
                let with = [&groups.group(kernel)[..], &[op]].concat();
                let why = prices.why_not(groups, &Change::new(groups, &[kernel], vec![with]));
                self.refused.insert(Refused {
                    first: computed(groups, kernel),
                    second: vec![op],
                    why,
                });
            }
        }
    }
}

/// The ops of a kernel but the moves.
pub fn computed(groups: &Groups, kernel: KernelId) -> Vec<OpId> {
    let group = groups.group(kernel).iter().copied();
    group.filter(|&op| !groups.is_move(op)).collect()
}
