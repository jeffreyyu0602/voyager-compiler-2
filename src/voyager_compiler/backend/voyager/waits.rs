//! Checks that all work waits for the work it needs, by following a module with
//! counters step by step, without its tensors.
//!
//! Whoever has waited for a piece of work knows that this is done, and all that
//! it had waited for itself. An access is right if it knows of the last write
//! of its slot, and a write also of the reads since.
use super::accesses::{accesses, names_its_matrix_unit, posts, Access, Agent, VECTOR};
use super::copies::{moved, sides, Runs};
use crate::codegen::bufferize::DispatchUnits;
use crate::codegen::ir::module::{fail, Arg, Module, OpId, RegionId, Result, ValueId};
use crate::codegen::ir::numbers::{given_at_end, is_arithmetic, split, steps, Number, Numbers};
use crate::codegen::ir::ops;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::rc::Rc;

/// Checks a synchronized module.
pub fn check(module: &Module, units: &DispatchUnits) -> Result<()> {
    follow(module, units, true).map(|_| ())
}

/// The copies that reach an element in DRAM which another copy of their kernel
/// wrote or has yet to read, each with one that it has to wait for.
pub fn meeting_in_dram(module: &Module, units: &DispatchUnits) -> Result<Vec<(OpId, OpId)>> {
    let reaches_both_ways = reaches_both_ways(module)?;
    match reaches_both_ways.is_empty() {
        true => Ok(vec![]),
        false => follow(module, units, false),
    }
}

fn follow(module: &Module, units: &DispatchUnits, checks: bool) -> Result<Vec<(OpId, OpId)>> {
    let mut check = Check {
        module,
        units,
        checks,
        in_dram: reaches_both_ways(module)?,
        met: HashMap::new(),
        meeting: vec![],
        waits: HashMap::new(),
    };
    let mut states = vec![State::default()];
    check.region(module.body, &mut states)?;
    for (counter, state) in states.iter().flat_map(|state| &state.counters) {
        if checks && state.seen < state.raised {
            let (name, seen, raised) = (&module[*counter].name, state.seen, state.raised);
            return fail(format!(
                "%{name} ends at {raised}, but the CPU waits for {seen} only"
            ));
        }
    }
    Ok(check.meeting)
}

/// The copies of a kernel whose buffer in DRAM it both loads from and stores to.
fn reaches_both_ways(module: &Module) -> Result<HashSet<OpId>> {
    let mut found = HashSet::new();
    for kernel in module.walk(module.body) {
        if module[kernel].target != ops::KERNEL {
            continue;
        }
        let mut copies: HashMap<ValueId, Vec<OpId>> = HashMap::new();
        for op in module.walk(module[kernel].regions[0]) {
            if let ops::ASYNC_LOAD | ops::ASYNC_STORE = module[op].target {
                let buffer = module.buffer(sides(module, op)?.0);
                copies.entry(buffer).or_default().push(op);
            }
        }
        for copies in copies.into_values() {
            let first = module[copies[0]].target;
            if copies.iter().any(|&op| module[op].target != first) {
                found.extend(copies);
            }
        }
    }
    Ok(found)
}

/// How far each counter is known to have come.
type Known = Vec<(ValueId, i64)>;

fn learn(known: &mut Known, counter: ValueId, count: i64) {
    match known.iter_mut().find(|(other, _)| *other == counter) {
        Some((_, known)) => *known = count.max(*known),
        None => known.push((counter, count)),
    }
}

/// One run of an operation, which was the `count`th to raise its counter.
#[derive(Clone, Copy)]
struct Work {
    op: OpId,
    counter: ValueId,
    count: i64,
}

/// Slots of a buffer, or elements in DRAM, up to `end`: who wrote them last, and
/// who has read them since. The CPU is done before anything else starts.
#[derive(Clone, Default)]
struct Span {
    end: i64,
    writer: Option<Work>,
    readers: Vec<Work>,
}

impl Span {
    /// What an access has to know of.
    fn needed(&self, writes: bool) -> impl Iterator<Item = Work> + '_ {
        let readers = self.readers.iter().filter(move |_| writes);
        self.writer.iter().chain(readers).copied()
    }
}

/// By its first element.
#[derive(Clone, Default)]
struct Spans(BTreeMap<i64, Span>);

impl Spans {
    fn split(&mut self, at: i64) {
        if let Some((_, span)) = self.0.range_mut(..at).next_back() {
            if span.end > at {
                let behind = span.clone();
                span.end = at;
                self.0.insert(at, behind);
            }
        }
    }

    fn record(&mut self, start: i64, end: i64, writes: bool, work: Option<Work>) {
        self.split(start);
        self.split(end);
        let mut at = start;
        while at < end {
            let next = self.0.range(at..end).next().map_or(end, |(&next, _)| next);
            let span = self.0.entry(at).or_insert_with(|| Span {
                end: next,
                ..Span::default()
            });
            if writes {
                span.writer = work;
                span.readers.clear();
            } else {
                span.readers.extend(work);
            }
            at = span.end;
        }
    }

    fn meeting(&self, start: i64, end: i64) -> impl Iterator<Item = &Span> {
        let before = self.0.range(..start).next_back();
        let before = before.filter(|(_, span)| span.end > start);
        let spans = before.into_iter().chain(self.0.range(start..end));
        spans.map(|(_, span)| span)
    }
}

#[derive(Clone, Default)]
struct Counter {
    raised: i64,
    /// What the CPU has waited for.
    seen: i64,
    /// What is known by who has waited for each number behind `seen`.
    known: VecDeque<Known>,
}

/// Where the program is.
#[derive(Clone, Default)]
struct State {
    numbers: Numbers,
    counters: HashMap<ValueId, Counter>,
    spans: HashMap<ValueId, Spans>,
}

struct Check<'a> {
    module: &'a Module,
    units: &'a DispatchUnits,
    /// False while it only looks for the copies that meet in DRAM.
    checks: bool,
    in_dram: HashSet<OpId>,
    /// What the operations met so far do each time.
    met: HashMap<OpId, Rc<Met<'a>>>,
    meeting: Vec<(OpId, OpId)>,
    /// What each of these copies waits for from then on.
    waits: HashMap<OpId, Vec<ValueId>>,
}

/// What an operation does each time it runs.
struct Met<'a> {
    accesses: Vec<Access>,
    /// Whose counter it raises, and that counter.
    raises: Option<(Agent, ValueId)>,
    /// What it waits for; for a dispatch, whether on the vector unit.
    waits: Vec<(bool, ValueId, &'a Arg)>,
}

impl<'a> Met<'a> {
    fn new(module: &'a Module, units: &DispatchUnits, op: OpId) -> Result<Self> {
        let operation = &module[op];
        let mut waits = vec![];
        if operation.target == ops::ASYNC_WAIT {
            let (counter, count) = (operation.arg("counter")?, operation.arg("threshold")?);
            waits.push((false, counter, count));
        }
        if operation.target == ops::DISPATCH {
            names_its_matrix_unit(module, units, op)?;
            let given: Vec<(&str, ValueId, &Arg)> = operation.arg("waits")?;
            let given = given.into_iter();
            waits.extend(given.map(|(unit, counter, count)| (unit == VECTOR, counter, count)));
        }
        let raises = match posts(module, units, op)? {
            None => None,
            Some(agent) => {
                let is_dispatch = operation.target == ops::DISPATCH;
                let counter = if is_dispatch { "post" } else { "counter" };
                match operation.arg::<Option<ValueId>>(counter)? {
                    Some(counter) => Some((agent, counter)),
                    None => return fail(format!("{}: it raises no counter", operation.name)),
                }
            }
        };
        let accesses = accesses(module, units, op)?;
        Ok(Self {
            accesses,
            raises,
            waits,
        })
    }
}

impl Check<'_> {
    /// Follows a region from each of `states` on. Where a condition is not known,
    /// there are more of them behind it.
    fn region(&mut self, region: RegionId, states: &mut Vec<State>) -> Result<()> {
        let module = self.module;
        for &op in &module[region].operations {
            let operation = &module[op];
            match operation.target {
                ops::KERNEL if !self.checks && !self.has_copies_to_follow(op) => {}
                ops::FUNC | ops::KERNEL => self.region(operation.regions[0], states)?,
                ops::FOR => {
                    let body = operation.regions[0];
                    let (step, carried) = split(&module[body].arguments)?;
                    let begins: Vec<&Arg> = operation.arg("init_args")?;
                    for state in states.iter_mut() {
                        state.numbers.bind(carried, &begins)?;
                    }
                    for index in steps(operation)? {
                        for state in states.iter_mut() {
                            state.numbers.set(step, Some(Number::Index(index)));
                        }
                        self.region(body, states)?;
                        for state in states.iter_mut() {
                            state.numbers.bind(carried, &given_at_end(module, body)?)?;
                        }
                    }
                    for state in states.iter_mut() {
                        for (&result, &last) in operation.results.iter().zip(carried) {
                            let last = state.numbers.get(&Arg::Value(last))?;
                            state.numbers.set(result, last);
                        }
                    }
                }
                ops::IF => self.condition(op, states)?,
                _ => {
                    for state in states.iter_mut() {
                        state.numbers.compute(module, op)?;
                        if !is_arithmetic(operation) {
                            self.run(op, state)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn has_copies_to_follow(&self, kernel: OpId) -> bool {
        let inside = self.module.walk(self.module[kernel].regions[0]);
        inside.iter().any(|op| self.in_dram.contains(op))
    }

    fn condition(&mut self, op: OpId, states: &mut Vec<State>) -> Result<()> {
        let operation = &self.module[op];
        let condition = operation.arg("condition")?;
        let mut taken = [vec![], vec![]];
        for state in states.drain(..) {
            match state.numbers.get(condition)? {
                Some(holds) => taken[usize::from(!holds.holds()?)].push(state),
                None => {
                    taken[0].push(state.clone());
                    taken[1].push(state);
                }
            }
        }
        for (branch, mut states_there) in taken.into_iter().enumerate() {
            if let Some(&region) = operation.regions.get(branch) {
                self.region(region, &mut states_there)?;
                for state in &mut states_there {
                    let gives = given_at_end(self.module, region)?;
                    state.numbers.bind(&operation.results, &gives)?;
                }
            }
            states.append(&mut states_there);
        }
        Ok(())
    }

    fn run(&mut self, op: OpId, state: &mut State) -> Result<()> {
        let met = match self.met.entry(op) {
            Entry::Occupied(met) => met.get().clone(),
            Entry::Vacant(new) => new
                .insert(Rc::new(Met::new(self.module, self.units, op)?))
                .clone(),
        };
        if self.module[op].target == ops::ASYNC_WAIT {
            for &(_, counter, count) in &met.waits {
                let count = self.reached(op, counter, count, state)?;
                state.see(counter, count);
            }
            return Ok(());
        }
        let accesses = &met.accesses;
        if self.in_dram.contains(&op) {
            self.meet(op, state)?;
        }
        let Some((agent, counter)) = met.raises else {
            if self.checks && !accesses.is_empty() {
                self.touch(op, accesses, &[Known::new(), Known::new()], None, state)?;
                record(accesses, None, state)?;
            }
            return Ok(());
        };
        let mut known = [Known::new(), Known::new()];
        for &(on_vector, counter, count) in &met.waits {
            let count = self.reached(op, counter, count, state)?;
            state.follows(&mut known[usize::from(on_vector)], counter, count);
        }
        if self.checks {
            // The copies of one buffer and direction run in order.
            let own = matches!(agent, Agent::Load(_) | Agent::Store(_)).then_some(counter);
            self.touch(op, accesses, &known, own, state)?;
        }
        let [mut all, vector] = known;
        for (counter, count) in vector {
            learn(&mut all, counter, count);
        }
        let work = state.raise(op, counter, all);
        if self.checks {
            record(accesses, Some(work), state)?;
        }
        if self.in_dram.contains(&op) {
            self.record_in_dram(op, work, state)?;
        }
        Ok(())
    }

    /// The number a wait is for. An error if the counter never gets there.
    fn reached(&self, op: OpId, counter: ValueId, count: &Arg, state: &State) -> Result<i64> {
        let count = state.numbers.index(count)?;
        let raised = state.counters.get(&counter).map_or(0, |c| c.raised);
        if count > raised {
            let (name, counter) = (&self.module[op].name, &self.module[counter].name);
            return fail(format!(
                "{name} waits for %{counter} to reach {count}, which is at {raised}"
            ));
        }
        Ok(count)
    }

    /// Checks what an operation touches in the scratchpad. `known` is what its
    /// matrix units and the vector unit have waited for, `own` a counter whose
    /// work is done in order.
    fn touch(
        &self,
        op: OpId,
        accesses: &[Access],
        known: &[Known; 2],
        own: Option<ValueId>,
        state: &State,
    ) -> Result<()> {
        for access in accesses {
            let (start, end) = slots(access, state)?;
            let known = &known[usize::from(access.agent == Agent::Vector)];
            let Some(spans) = state.spans.get(&access.buffer) else {
                continue;
            };
            for span in spans.meeting(start, end) {
                for before in span.needed(access.writes) {
                    let waited = |&(counter, count): &(ValueId, i64)| {
                        counter == before.counter && count >= before.count
                    };
                    if own == Some(before.counter) || known.iter().any(waited) {
                        continue;
                    }
                    if state.counters[&before.counter].seen >= before.count {
                        continue;
                    }
                    let does = if access.writes { "writes" } else { "reads" };
                    let name = |op: OpId| &self.module[op].name;
                    return fail(format!(
                        "{} {does} slot {start} of %{} without waiting for {}, number {} of %{}",
                        name(op),
                        self.module[access.buffer].name,
                        name(before.op),
                        before.count,
                        self.module[before.counter].name,
                    ));
                }
            }
        }
        Ok(())
    }

    /// Has a copy see what it meets in DRAM: an error if it checks, else a wait
    /// that it needs from then on.
    fn meet(&mut self, op: OpId, state: &mut State) -> Result<()> {
        for &counter in self.waits.get(&op).into_iter().flatten() {
            let raised = state.counters.get(&counter).map_or(0, |c| c.raised);
            state.see(counter, raised);
        }
        let own: Option<ValueId> = self.module[op].arg("counter")?;
        let writes = self.module[op].target == ops::ASYNC_STORE;
        let (buffer, runs) = self.in_dram(op, state)?;
        let mut needed: Vec<Work> = vec![];
        if let Some(spans) = state.spans.get(&buffer) {
            runs.each(|start, end| {
                for before in spans
                    .meeting(start, end)
                    .flat_map(|span| span.needed(writes))
                {
                    let is_seen = state.counters[&before.counter].seen >= before.count;
                    let is_listed = needed.iter().any(|other| other.counter == before.counter);
                    if !is_seen && own != Some(before.counter) && !is_listed {
                        needed.push(before);
                    }
                }
            });
        }
        for before in needed {
            if self.checks {
                let name = |op: OpId| &self.module[op].name;
                return fail(format!(
                    "{} meets {} in DRAM without a wait",
                    name(op),
                    name(before.op)
                ));
            }
            self.meeting.push((op, before.op));
            self.waits.entry(op).or_default().push(before.counter);
            state.see(before.counter, state.counters[&before.counter].raised);
        }
        Ok(())
    }

    fn record_in_dram(&self, op: OpId, work: Work, state: &mut State) -> Result<()> {
        let writes = self.module[op].target == ops::ASYNC_STORE;
        let (buffer, runs) = self.in_dram(op, state)?;
        let spans = state.spans.entry(buffer).or_default();
        runs.each(|start, end| spans.record(start, end, writes, Some(work)));
        Ok(())
    }

    /// The buffer in DRAM that a copy reaches, and which elements: all of them if
    /// that follows from what a tensor holds.
    fn in_dram(&self, op: OpId, state: &State) -> Result<(ValueId, Runs)> {
        let module = self.module;
        let buffer = module.buffer(sides(module, op)?.0);
        let sizes = moved(module, op, &state.numbers)?;
        let runs = Runs::of_copy(module, op, &state.numbers, &sizes)?;
        let whole = Runs {
            first: 0,
            length: module[buffer].typ.shape().iter().product(),
            outer: vec![],
        };
        Ok((buffer, runs.unwrap_or(whole)))
    }
}

/// Notes who has touched these slots last.
fn record(accesses: &[Access], work: Option<Work>, state: &mut State) -> Result<()> {
    for access in accesses {
        let (start, end) = slots(access, state)?;
        let spans = state.spans.entry(access.buffer).or_default();
        spans.record(start, end, access.writes, work);
    }
    Ok(())
}

/// The slots that an access touches.
fn slots(access: &Access, state: &State) -> Result<(i64, i64)> {
    let Some(slot) = &access.slot else {
        return Ok((0, access.slots));
    };
    let slot = state.numbers.index(slot)?;
    match (0..access.slots).contains(&slot) {
        true => Ok((slot, slot + 1)),
        false => fail(format!("slot {slot} of {}", access.slots)),
    }
}

impl State {
    /// `known` learns all that follows from this counter having reached `count`.
    fn follows(&self, known: &mut Known, counter: ValueId, count: i64) {
        let Some(state) = self.counters.get(&counter) else {
            return;
        };
        if count > state.seen {
            for &(counter, count) in &state.known[(count - state.seen - 1) as usize] {
                learn(known, counter, count);
            }
        }
    }

    /// The CPU has waited until this counter reached `count`.
    fn see(&mut self, counter: ValueId, count: i64) {
        let mut known = Known::new();
        self.follows(&mut known, counter, count);
        for (counter, count) in known {
            if let Some(counter) = self.counters.get_mut(&counter) {
                let new = (count - counter.seen).max(0);
                counter.known.drain(..new as usize);
                counter.seen += new;
            }
        }
    }

    /// `op`, which has waited for all that is `known`, raises its counter.
    fn raise(&mut self, op: OpId, counter: ValueId, mut known: Known) -> Work {
        let state = self.counters.entry(counter).or_default();
        // The work of one counter is done in order.
        if let Some(before) = state.known.back() {
            for &(counter, count) in before {
                learn(&mut known, counter, count);
            }
        }
        state.raised += 1;
        let count = state.raised;
        learn(&mut known, counter, count);
        state.known.push_back(known);
        Work { op, counter, count }
    }
}
