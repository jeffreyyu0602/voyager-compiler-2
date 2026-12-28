//! The timing rules of the accelerator. The planner calls them for the steps of a
//! plan, the estimator for the operations of a program. They know neither. Both
//! callers keep the times of the tiles, and tell when what a dispatch waits for is
//! there, and how long each piece of work takes.
use crate::backend::voyager::hardware::{
    ceil, CPU_ADDRESS_CYCLES, CPU_SIGNAL_CYCLES, CPU_WAIT_CYCLES, MATRIX_DEPTH,
    MATRIX_WRITE_CYCLES, VECTOR_DEPTH, VECTOR_DISPATCH_CYCLES, VECTOR_WRITE_CYCLES,
};
use crate::codegen::plan::{Engine, Price};

/// When each unit is free next, and when the units took what their queues hold.
pub type Clock = [i64; CLOCKS];
pub const CPU: usize = 0;
/// The engine of the DMA for loads, and the one for stores.
pub const LOADS: usize = 1;
pub const STORES: usize = 2;
/// The unit of the matrix ops: the array or the matrix-vector unit. A matrix op on one
/// runs behind that on the other.
pub const MATRIX_OP: usize = 3;
pub const VECTOR: usize = 4;
/// When the last matrix op started, and the last run of the vector unit.
const MATRIX_OP_START: usize = 5;
pub const VECTOR_START: usize = 6;
/// When the vector unit had read the last rows of a matrix op.
pub const ROWS_READ: usize = 7;
/// The oldest first.
pub const MATRIX_OP_QUEUE: usize = 8;
const VECTOR_QUEUE: usize = MATRIX_OP_QUEUE + MATRIX_DEPTH;
pub const CLOCKS: usize = VECTOR_QUEUE + VECTOR_DEPTH;
const _: () = assert!(MATRIX_DEPTH == 2 && VECTOR_DEPTH == 1);

/// The cycles the CPU needs to issue a dispatch. Those for the parameters of a unit
/// are in two parts, between which the unit's queue must have room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sends {
    /// For the commands to wait and to signal, and to compute addresses.
    pub commands: i64,
    pub matrix_op: [i64; 2],
    pub sparse: [i64; 2],
    pub vector: [i64; 2],
    /// For all further runs of the vector unit.
    pub further: i64,
}

impl Sends {
    /// Of a dispatch that has so many waits.
    #[inline]
    pub fn new(price: &Price, waits: i64) -> Self {
        Self {
            // Each wait, the counter it raises, and the addresses that change.
            commands: waits * CPU_WAIT_CYCLES
                + CPU_SIGNAL_CYCLES
                + price.moving * CPU_ADDRESS_CYCLES,
            matrix_op: MATRIX_WRITE_CYCLES,
            sparse: MATRIX_WRITE_CYCLES,
            vector: VECTOR_WRITE_CYCLES,
            further: (price.runs.len().max(1) as i64 - 1) * VECTOR_DISPATCH_CYCLES,
        }
    }
}

/// What the CPU does while it issues a dispatch, and the vector unit for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Issue {
    /// It sends commands and parameters.
    Sends,
    /// It stands still, since the queue of a unit is full.
    IsFull,
    /// The vector unit runs, of a dispatch that takes several runs.
    Runs,
}

/// When a dispatch is issued, and when its units work.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ran {
    /// When the CPU has sent the parameters of the matrix op and of the vector unit.
    pub sent: [i64; 2],
    /// When the CPU goes on.
    pub issued: i64,
    /// When the unit of the matrix op has all it waits for, its parameters too.
    pub matrix_op_ready: i64,
    /// When it takes the dispatch out of its queue.
    pub taken: i64,
    pub matrix_op: [i64; 2],
    /// While that unit stands still, since the vector unit is not there yet.
    pub stalled: Option<[i64; 2]>,
    pub vector_ready: i64,
    /// When the vector unit takes the dispatch out of its queue, and its last run.
    pub vector_taken: i64,
    pub last_taken: i64,
    /// When it starts, when it begins to compute, and its end.
    pub vector: [i64; 3],
    /// When it starts its last run.
    pub last_start: i64,
    pub done: i64,
}

/// The CPU stands still until then.
#[inline]
pub fn wait(clock: &mut Clock, until: i64) {
    clock[CPU] = clock[CPU].max(until);
}

/// The CPU computes.
#[inline]
pub fn work(clock: &mut Clock, cycles: i64) {
    clock[CPU] += cycles;
}

/// What a load does to the stores that are under way: each that ends behind `from`
/// ends later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Delay {
    pub from: i64,
    pub cycles: i64,
}

impl Delay {
    #[inline]
    pub fn of(&self, end: i64) -> i64 {
        end + if end > self.from { self.cycles } else { 0 }
    }
}

/// When a copy runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copied {
    /// When its engine turns to it.
    pub start: i64,
    /// When its first data move, if no load is in the way of a store.
    pub first: i64,
    pub end: i64,
    /// Of a load beside stores.
    pub delay: Option<Delay>,
}

/// The CPU takes `issue` cycles to hand a copy over. The first data move after the
/// `latency` of the DRAM, but an engine asks for those of its next copy while those
/// of the copy before still move. All of them take `stream` cycles.
///
/// The engines share the DRAM. Loads go first, so a store stands still while the data
/// of a load move.
#[inline]
pub fn copy(clock: &mut Clock, loads: bool, issue: i64, latency: i64, stream: i64) -> Copied {
    clock[CPU] += issue;
    let engine = engine(loads);
    let (handed, free) = (clock[CPU], clock[engine]);
    let first = free.max(handed + latency);
    let mut end = first + stream;
    let mut delay = None;
    if !loads {
        end += (clock[LOADS] - first).max(0);
    } else if clock[STORES] > first {
        delay = Some(Delay {
            from: first,
            cycles: stream,
        });
        clock[STORES] += stream;
    }
    clock[engine] = end;
    Copied {
        start: free.max(handed),
        first,
        end,
        delay,
    }
}

/// The one of the DMA that runs a copy.
#[inline]
pub fn engine(loads: bool) -> usize {
    if loads {
        LOADS
    } else {
        STORES
    }
}

/// The CPU issues a dispatch. `matrix_op_ready` and `vector_ready` tell when what
/// each of its units waits for is there. `tell` hears what the CPU does, from when
/// until when.
#[inline]
pub fn dispatch(
    clock: &mut Clock,
    price: &Price,
    sends: &Sends,
    matrix_op_ready: i64,
    vector_ready: i64,
    mut tell: impl FnMut(Issue, i64, i64),
) -> Ran {
    let mut ran = Ran::default();
    let mut cpu = clock[CPU];
    let mut go_on = |cpu: &mut i64, until: i64, issue: Issue| {
        if until > *cpu {
            tell(issue, *cpu, until);
            *cpu = until;
        }
    };
    let commands = cpu + sends.commands;
    go_on(&mut cpu, commands, Issue::Sends);
    // The parameters of a unit go in up to where its queue is full. The rest
    // follows once the unit takes the oldest dispatch in it.
    let mut send = |cpu: &mut i64, [first, rest]: [i64; 2], taken: i64| {
        let until = *cpu + first;
        go_on(cpu, until, Issue::Sends);
        go_on(cpu, taken, Issue::IsFull);
        let until = *cpu + rest;
        go_on(cpu, until, Issue::Sends);
    };
    let multiplies = price.engine != Engine::None;
    if multiplies {
        send(&mut cpu, sends.matrix_op, clock[MATRIX_OP_QUEUE]);
        if price.spmm {
            // The sparse unit starts with the array, so its queue is never the
            // fuller one.
            send(&mut cpu, sends.sparse, 0);
        }
        ran.sent[0] = cpu;
        // The unit takes the parameters when it has started the matrix op before.
        // It fills with operands while that one still runs.
        let ready = cpu.max(matrix_op_ready);
        ran.taken = ready.max(clock[MATRIX_OP_START]);
        let start = clock[MATRIX_OP].max(ready + price.fill);
        ran.matrix_op_ready = ready;
        ran.matrix_op = [start, start + price.span];
        ran.done = ran.matrix_op[1] + price.tail;
    }
    if price.vector {
        send(&mut cpu, sends.vector, clock[VECTOR_QUEUE]);
        ran.sent[1] = cpu;
        // It takes the settings as the unit of the matrix op does.
        let ready = cpu.max(vector_ready);
        ran.vector_ready = ready;
        ran.vector_taken = ready.max(clock[VECTOR_START]);
        ran.last_taken = ran.vector_taken;
        if multiplies {
            // The matrix op runs ahead until the buffers behind it are full. It goes on
            // when the vector unit has read one of them. That one computes from the
            // first row of results on.
            let begins = ready.max(clock[VECTOR]);
            let [start, end] = ran.matrix_op;
            let cycles = |steps: i64| ceil(steps * price.span, price.steps);
            let full = start + cycles(price.lead_steps).min(price.span);
            let goes_on = begins + price.resume;
            if full < end && full < goes_on {
                // Rows of the pass before were in the buffers until then.
                ran.stalled = Some([full.max(clock[ROWS_READ]), goes_on]);
                ran.matrix_op[1] = end + goes_on - full;
            }
            let first_row = start + price.skew + cycles(price.first_row_steps);
            let computes = begins.max(first_row);
            ran.done = (computes + price.riding).max(ran.matrix_op[1] + price.tail);
            ran.vector = [begins, computes, ran.done];
            ran.last_start = begins;
        } else {
            let start = clock[VECTOR].max(ready + price.fill);
            let mut end = start + price.runs.first().unwrap_or(&price.span);
            ran.last_start = start;
            if let [_, further @ ..] = &price.runs[..] {
                let mut run = start;
                go_on(&mut run, end, Issue::Runs);
                // The queue holds the settings of one run. A run starts when they are in.
                let [_, rest] = sends.vector;
                let first = sends.further / further.len() as i64 - rest;
                let mut sent = cpu;
                for cycles in further {
                    sent += first;
                    if ran.last_taken > sent {
                        go_on(&mut cpu, sent, Issue::Sends);
                        go_on(&mut cpu, ran.last_taken, Issue::IsFull);
                        sent = cpu;
                    }
                    sent += rest;
                    ran.last_taken = sent.max(ran.last_start);
                    ran.last_start = sent.max(end);
                    end = ran.last_start + cycles;
                    run = ran.last_start;
                    go_on(&mut run, end, Issue::Runs);
                }
                go_on(&mut cpu, sent, Issue::Sends);
            }
            ran.vector = [start, start, end];
            ran.done = end + price.tail;
        }
    }
    ran.issued = cpu;
    set(clock, price, &ran);
    ran
}

/// Moves the clock behind a dispatch that ran at these times.
#[inline]
pub fn set(clock: &mut Clock, price: &Price, ran: &Ran) {
    clock[CPU] = ran.issued;
    if price.engine != Engine::None {
        clock[MATRIX_OP_QUEUE] = clock[MATRIX_OP_QUEUE + 1];
        clock[MATRIX_OP_QUEUE + 1] = ran.taken;
        [clock[MATRIX_OP_START], clock[MATRIX_OP]] = ran.matrix_op;
    }
    if price.vector {
        clock[VECTOR] = ran.done;
        clock[VECTOR_START] = ran.last_start;
        clock[VECTOR_QUEUE] = ran.last_taken;
        if price.engine != Engine::None {
            clock[ROWS_READ] = ran.done;
        }
    }
}
