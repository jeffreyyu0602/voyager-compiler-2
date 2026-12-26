//! How many waits a pass gets, before there is a program. Each of its units waits
//! once for each counter that is raised by work on a buffer it touches, if one of the
//! two writes that buffer: work ahead of the pass, or anywhere in the same loop. Sync
//! makes the waits of a program by the same rule (`synchronize.rs`).
use super::timing::{Touch, COUNTERS, LOAD, MATRIX, RIDING, STORE, VEC};
use super::traffic::Traffic;
use super::Work;
use crate::codegen::plan::{PassId, Plan};

/// Which counters the work on each buffer raises: all that touches it, and what
/// writes it.
#[derive(Default)]
pub struct Raised(Vec<[[bool; COUNTERS]; 2]>);

impl Raised {
    pub fn new(buffers: usize) -> Self {
        Self(vec![Default::default(); buffers])
    }

    /// Notes copies, or a pass, that touch these buffers.
    pub fn note(&mut self, touches: &[Touch]) {
        for &(buffer, agent, write) in touches {
            // A pass raises one counter, that of the unit that ends it.
            let counter = if agent == RIDING { VEC } else { agent };
            self.0[buffer][0][counter] = true;
            self.0[buffer][1][counter] |= write;
        }
    }

    /// How many waits a pass gets that touches these buffers, each unit a buffer once.
    pub fn waits(&self, touches: &[Touch]) -> i64 {
        // On how many of its buffers a unit has to wait for a counter.
        let buffers = |on_vector: bool, counter: usize| {
            let own = touches.iter().filter(|touch| (touch.1 == VEC) == on_vector);
            own.filter(|&&(buffer, _, write)| self.0[buffer][usize::from(!write)][counter])
                .count()
        };
        let of_unit = |on_vector| {
            // Each buffer has counters of its own for its copies.
            let copies = buffers(on_vector, LOAD) + buffers(on_vector, STORE);
            copies + buffers(on_vector, MATRIX).min(1) + buffers(on_vector, VEC).min(1)
        };
        (of_unit(false) + of_unit(true)) as i64
    }
}

/// How many waits each pass of a plan gets. `touched` is by pass, too.
pub fn waits_by_pass(
    plan: &Plan,
    traffic: &Traffic,
    works: &[Work],
    touched: &[Vec<Touch>],
) -> Vec<i64> {
    let load = |buffer| (buffer, LOAD, true);
    let store = |buffer| (buffer, STORE, false);
    let loads = traffic.loads.iter().map(|copy| load(copy.buffer));
    let stores = traffic.stores.iter().map(|copy| store(copy.buffer));
    let (mut loads, mut stores): (Vec<_>, Vec<_>) = (loads.collect(), stores.collect());
    if let Some(sparse) = &plan.sparse {
        // The pointers of a matrix that is read are a load like others.
        let entries = [sparse.data, sparse.indices];
        match sparse.counts {
            None => loads.extend(entries.map(load)),
            Some(_) => stores.extend(entries.into_iter().chain([sparse.pointers]).map(store)),
        }
    }
    // The CPU raises no counter.
    let on_units = |pass: &PassId| works[*pass].host_cycles.is_none();
    let passes: Vec<_> = plan.order.iter().copied().filter(on_units).collect();
    let mut raised = Raised::new(plan.buffers.len());
    raised.note(&loads);
    // In a loop, what stands behind a pass has run in the step before.
    if plan.steps() > 1 {
        raised.note(&stores);
        passes.iter().for_each(|&pass| raised.note(&touched[pass]));
    }
    let mut waits = vec![0; plan.passes.len()];
    for pass in passes {
        waits[pass] = raised.waits(&touched[pass]);
        raised.note(&touched[pass]);
    }
    waits
}
