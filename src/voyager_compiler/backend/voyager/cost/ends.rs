//! What a unit cannot do beside its own work: the loads and passes that its first pass
//! waits for, and what is made from its last one. With the work itself these are the
//! fewest cycles of a plan, known without its timeline.
use super::{Traffic, Work};
use crate::codegen::plan::*;

/// Buffers, by bits.
type Set = u64;

/// A plan with what is known of its passes.
pub struct Ends<'a> {
    pub plan: &'a Plan,
    pub traffic: &'a Traffic,
    pub works: &'a [Work],
    pub prices: &'a [Price],
}

impl Ends<'_> {
    /// The fewest cycles that the plan takes, by the unit for which these are the most.
    pub fn least(&self) -> i64 {
        if self.plan.buffers.len() > Set::BITS as usize {
            return 0;
        }
        let sides = [true, false].map(|is_matrix| {
            let passes = 0..self.plan.passes.len();
            let own = passes.filter(|&pass| self.is_on(pass, is_matrix));
            let times = |pass: PassId| self.plan.times(&self.plan.passes[pass].on);
            let work: i64 = own.map(|pass| times(pass) * self.prices[pass].span).sum();
            match work > 0 {
                true => work + self.ahead(is_matrix) + self.behind(is_matrix),
                false => 0,
            }
        });
        sides[0].max(sides[1])
    }

    /// Whether a pass keeps the matrix unit busy all along, or else the vector unit.
    fn is_on(&self, pass: PassId, is_matrix: bool) -> bool {
        let units = self.plan.passes[pass].units;
        match units.matrix_op {
            Some(_) => is_matrix,
            None => !is_matrix && units.vector && self.works[pass].host_cycles.is_none(),
        }
    }

    /// The buffers that a pass waits for: behind a matrix op those that the vector unit
    /// reads can still come.
    fn waits_for(&self, pass: PassId) -> Set {
        let own = &self.plan.passes[pass];
        let factors = self.works[pass].matrix_op_reads;
        let mut buffers = 0;
        for (nth, read) in own.reads.iter().enumerate() {
            let is_factor = own.units.matrix_op.is_none() || factors >> nth & 1 == 1;
            if let Held::Tile(buffer, _) = read.held {
                buffers |= Set::from(is_factor) << buffer;
            }
        }
        buffers
    }

    fn writes(&self, pass: PassId) -> Set {
        let writes = self.plan.passes[pass].writes.iter();
        writes.fold(0, |all, write| all | 1 << write.into)
    }

    /// The passes of a step, in order.
    fn passes_at(&self, at: &Position) -> Vec<PassId> {
        let order = self.plan.order.iter().copied();
        let runs = |&pass: &PassId| self.plan.runs(&self.plan.passes[pass].on, at);
        order.filter(runs).collect()
    }

    /// The cycles until the first pass of a unit starts. The loads of all it is made from
    /// come one behind the other.
    fn ahead(&self, is_matrix: bool) -> i64 {
        let first = Position::default();
        let passes = self.passes_at(&first);
        let Some(own) = passes.iter().position(|&pass| self.is_on(pass, is_matrix)) else {
            return 0;
        };
        let mut needs = self.waits_for(passes[own]);
        let mut computed = 0;
        for &pass in passes[..own].iter().rev() {
            if self.writes(pass) & needs != 0 {
                needs |= self.waits_for(pass);
                computed += self.prices[pass].span;
            }
        }
        let loads = self.traffic.loads.iter();
        let loads =
            loads.filter(|load| needs >> load.buffer & 1 == 1 && self.plan.runs(&load.on, &first));
        let loaded: i64 = loads.map(|load| load.moved(self.plan, &first).1).sum();
        match loaded > 0 {
            true => self.traffic.latency + loaded.max(computed),
            false => computed,
        }
    }

    /// The cycles from the end of the last pass of a unit to the end of the plan: what
    /// the other unit makes from it, and the stores of that.
    fn behind(&self, is_matrix: bool) -> i64 {
        let mut last = Position::default();
        for (place, own) in last.iter_mut().zip(self.plan.loops.iter()) {
            *place = own.steps - 1;
        }
        let passes = self.passes_at(&last);
        let Some(own) = passes.iter().rposition(|&pass| self.is_on(pass, is_matrix)) else {
            return 0;
        };
        let mut made = self.writes(passes[own]);
        let mut computed = 0;
        for &pass in &passes[own + 1..] {
            if self.waits_for(pass) & made != 0 {
                made |= self.writes(pass);
                computed += self.prices[pass].span;
            }
        }
        let stores = self.traffic.stores.iter();
        let stores = stores
            .filter(|store| made >> store.buffer & 1 == 1 && self.plan.runs(&store.on, &last));
        let stored: i64 = stores.map(|store| store.cycles).sum();
        computed.max(stored)
    }
}
