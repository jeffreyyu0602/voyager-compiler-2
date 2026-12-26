//! Orders the units, the copies and the CPU: counters, and what waits for them.
//!
//! Each unit, and the copies into and out of each buffer of the scratchpad, run
//! on their own. A kernel has a counter for each of them, which every dispatch
//! or copy raises by one when it is done. What needs the work of another one
//! waits until its counter has reached the number of that work.
//!
//! The walk knows for each slot of a buffer which work wrote it last, and which
//! touched it last. In straight code its number is a constant. A loop carries
//! the numbers that change in it, and a condition gives them.
//!
//! An operation waits once for each counter that is raised by work on a buffer it
//! touches, if one of the two writes that buffer: work ahead of it, or anywhere in
//! a loop around it. A counter only rises, so of several numbers the largest is
//! enough. The price of a pass counts its waits by the same rule, before there is a
//! program. So a dispatch also keeps a wait that is met on all steps.
use super::accesses::{accesses, posts, units_of, Access, Agent, VECTOR};
use super::buffers;
use super::hardware::INTRA_OP_COUNTER;
use super::waits;
use crate::codegen::bufferize::DispatchUnits;
use crate::codegen::ir::check::{check, Stage};
use crate::codegen::ir::module::{fail, Arg, Dtype, Module, OpId, RegionId};
use crate::codegen::ir::module::{Result, Space, Type, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::simplify::simplify;
use indexmap::{IndexMap, IndexSet};
use std::collections::{HashMap, HashSet};

/// The waits that a unit can queue for one dispatch.
const WAITS_PER_UNIT: usize = 16;
const UNITS: [Agent; 2] = [Agent::Matrix, Agent::Vector];

/// Adds counters and waits to a module with buffers.
pub fn synchronize(module: Module, units: &DispatchUnits) -> Result<Module> {
    let mut ordered = module.clone();
    add_waits(&mut ordered, units, &[])?;
    // Two copies of a kernel can meet in DRAM too. Only a run tells which do.
    let meeting = waits::meeting_in_dram(&ordered, units)?;
    if !meeting.is_empty() {
        ordered = module;
        add_waits(&mut ordered, units, &meeting)?;
    }
    simplify(&mut ordered)?;
    drop_met_waits(&mut ordered)?;
    check(&ordered, Stage::Synchronized)?;
    Ok(ordered)
}

/// Drops the waits of the CPU that hold anyway, now that their numbers are known:
/// for 0, which every counter starts at, and for what the same region has waited
/// for already.
fn drop_met_waits(module: &mut Module) -> Result<()> {
    let mut waited: HashMap<RegionId, Vec<(ValueId, Arg)>> = HashMap::new();
    for op in module.walk(module.body) {
        let operation = &module[op];
        if operation.target != ops::ASYNC_WAIT {
            continue;
        }
        let count: &Arg = operation.arg("threshold")?;
        let wait = (operation.arg("counter")?, count.clone());
        let waited = waited.entry(operation.parent).or_default();
        if *count == Arg::Int(0) || waited.contains(&wait) {
            module.erase_node(op)?;
        } else {
            waited.push(wait);
        }
    }
    Ok(())
}

/// Each copy of `meeting` also waits for all that the copy beside it is one of.
fn add_waits(module: &mut Module, units: &DispatchUnits, meeting: &[(OpId, OpId)]) -> Result<()> {
    let mut kernels = module.walk(module.body);
    kernels.retain(|&op| module[op].target == ops::KERNEL);
    for op in kernels {
        let mut kernel = Kernel {
            region: module[op].regions[0],
            module,
            units,
            meeting,
            copies: HashMap::new(),
            written: HashSet::new(),
            changed: HashMap::new(),
            counters: IndexMap::new(),
            waited: vec![],
            computed: vec![],
        };
        kernel.synchronize()?;
    }
    Ok(())
}

/// A number the walk keeps: how much an agent has done, or by the count of the
/// agent `posts`, the last work of `agent` on a slot of a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Key {
    Done(Agent),
    Slot {
        writes: bool,
        agent: Agent,
        buffer: ValueId,
        slot: i64,
        posts: Agent,
    },
}

/// These numbers at one place of the program: constants, or computed by it. One
/// that is not there is 0.
type State = IndexMap<Key, Arg>;

/// Until the counter of the agent has reached the number.
type Wait = (Agent, Arg);

struct Kernel<'a> {
    module: &'a mut Module,
    units: &'a DispatchUnits,
    region: RegionId,
    meeting: &'a [(OpId, OpId)],
    /// The copies into and out of each buffer.
    copies: HashMap<ValueId, Vec<Agent>>,
    /// The buffers that something writes.
    written: HashSet<ValueId>,
    /// By loop, the numbers that change in it.
    changed: HashMap<OpId, IndexSet<Key>>,
    counters: IndexMap<Agent, ValueId>,
    /// By region around this place: what the CPU has waited for there, and what
    /// it has computed.
    waited: Vec<Vec<Wait>>,
    computed: Vec<Vec<(Target, Vec<Arg>, Arg)>>,
}

impl Kernel<'_> {
    fn synchronize(&mut self) -> Result<()> {
        self.explore(self.region)?;
        let mut state = State::new();
        self.waited.push(vec![]);
        self.computed.push(vec![]);
        self.walk(self.region, &mut state)?;
        // The kernel is done when all is, the copies first.
        let end = self.last(self.region);
        let mut agents: Vec<_> = self.counters.keys().copied().collect();
        agents.sort_by_key(|agent| UNITS.contains(agent));
        for agent in agents {
            let wait = (agent, value(&state, Key::Done(agent)));
            if !self.has_waited(&wait) {
                self.wait(end, wait)?;
            }
        }
        Ok(())
    }

    /// Finds what is copied and written, and the numbers that change in each
    /// loop. Returns those that change in `region`.
    fn explore(&mut self, region: RegionId) -> Result<IndexSet<Key>> {
        let mut changed = IndexSet::new();
        for op in self.module[region].operations.clone() {
            for inner in self.module[op].regions.clone() {
                if self.module[op].target == ops::DISPATCH {
                    continue;
                }
                let inside = self.explore(inner)?;
                if self.module[op].target == ops::FOR {
                    self.changed.insert(op, inside.clone());
                }
                changed.extend(inside);
            }
            let Some(posts) = posts(self.module, self.units, op)? else {
                continue;
            };
            if let Agent::Load(buffer) | Agent::Store(buffer) = posts {
                let copies = self.copies.entry(buffer).or_default();
                if !copies.contains(&posts) {
                    copies.push(posts);
                }
            }
            changed.insert(Key::Done(posts));
            for access in accesses(self.module, self.units, op)? {
                if access.writes {
                    self.written.insert(access.buffer);
                }
                for slot in 0..access.slots {
                    if !matches!(access.slot, Some(Arg::Int(other)) if other != slot) {
                        changed.extend(keys(&access, slot, posts));
                    }
                }
            }
        }
        Ok(changed)
    }

    /// Walks a region of a loop or a condition. What the CPU has waited for there,
    /// or computed, does not hold behind it.
    fn walk_inside(&mut self, region: RegionId, state: &mut State) -> Result<()> {
        self.waited.push(vec![]);
        self.computed.push(vec![]);
        self.walk(region, state)?;
        self.waited.pop();
        self.computed.pop();
        Ok(())
    }

    fn walk(&mut self, region: RegionId, state: &mut State) -> Result<()> {
        for op in self.module[region].operations.clone() {
            match self.module[op].target {
                ops::FOR => self.walk_loop(op, state)?,
                ops::IF => self.walk_condition(op, state)?,
                _ => self.order(op, state)?,
            }
        }
        Ok(())
    }

    /// The loop carries the numbers that change in it.
    fn walk_loop(&mut self, op: OpId, state: &mut State) -> Result<()> {
        let changed = self.changed.remove(&op).unwrap_or_default();
        let body = self.module[op].regions[0];
        let mut inside = state.clone();
        for &key in &changed {
            let given = self.module.add_argument(body, "count", Type::Index);
            inside.insert(key, Arg::Value(given));
        }
        self.walk_inside(body, &mut inside)?;
        self.give(body, &changed, &inside)?;
        let mut args = self.module[op].args.clone();
        if args.len() < 4 {
            args.push(Arg::List(vec![]));
        }
        if let Arg::List(carried) = &mut args[3] {
            carried.extend(changed.iter().map(|&key| value(state, key)));
        }
        self.replace(op, args, vec![body], &changed, state)
    }

    /// The condition gives the numbers that change in one of its branches.
    fn walk_condition(&mut self, op: OpId, state: &mut State) -> Result<()> {
        let mut regions = self.module[op].regions.clone();
        let mut changed = IndexSet::new();
        let mut branches = vec![];
        for &region in &regions {
            let mut inside = state.clone();
            self.walk_inside(region, &mut inside)?;
            let differs = |key: &&Key| value(&inside, **key) != value(state, **key);
            changed.extend(inside.keys().filter(differs).copied());
            branches.push(inside);
        }
        if changed.is_empty() {
            return Ok(());
        }
        if regions.len() < 2 {
            // Where it does not hold, all stays as it was.
            let otherwise = self.module.create_region(vec![]);
            let point = self.module.inserting_at_end(otherwise);
            self.create(ops::SCF_YIELD, vec![Arg::List(vec![])], "yield")?;
            self.module.inserting_at(point);
            regions.push(otherwise);
            branches.push(state.clone());
        }
        for (&region, inside) in regions.iter().zip(&branches) {
            self.give(region, &changed, inside)?;
        }
        let args = self.module[op].args.clone();
        self.replace(op, args, regions, &changed, state)
    }

    /// Has a region give these numbers too, behind what it gives already.
    fn give(&mut self, region: RegionId, keys: &IndexSet<Key>, state: &State) -> Result<()> {
        let end = self.last(region);
        let given = self.module[end].arg::<Vec<&Arg>>("values")?;
        let given = given.into_iter().cloned();
        let given = given.chain(keys.iter().map(|&key| value(state, key)));
        let given = Arg::List(given.collect());
        self.module.update_arg(end, "values", given)
    }

    /// Makes a loop or a condition anew, whose regions now give `keys` too. Behind
    /// it these numbers are its results.
    fn replace(
        &mut self,
        op: OpId,
        args: Vec<Arg>,
        regions: Vec<RegionId>,
        keys: &IndexSet<Key>,
        state: &mut State,
    ) -> Result<()> {
        let before = self.module[op].results.len();
        let all: Vec<_> = (0..before).collect();
        let op = self.module.replace_node(op, args, regions, &all)?;
        for (&key, &result) in keys.iter().zip(&self.module[op].results[before..]) {
            state.insert(key, Arg::Value(result));
        }
        Ok(())
    }

    /// Has one operation wait for what it needs, and raise its counter.
    fn order(&mut self, op: OpId, state: &mut State) -> Result<()> {
        let accesses = accesses(self.module, self.units, op)?;
        let mut waits = vec![];
        for agent in accesses.iter().map(|a| a.agent).collect::<IndexSet<_>>() {
            let accesses: Vec<_> = accesses.iter().filter(|a| a.agent == agent).collect();
            let needed = self.needed(op, agent, &accesses, state)?;
            if !UNITS.contains(&agent) {
                for wait in needed {
                    if !self.has_waited(&wait) {
                        self.wait(op, wait)?;
                    }
                }
                continue;
            }
            if needed.len() > WAITS_PER_UNIT {
                let name = &self.module[op].name;
                return fail(format!(
                    "{name}: more than {WAITS_PER_UNIT} waits of one unit"
                ));
            }
            for (posts, number) in needed {
                let unit = Arg::Str(self.unit(op, agent)?);
                let counter = Arg::Value(self.counter(posts)?);
                waits.push(Arg::List(vec![unit, counter, number]));
            }
        }
        let Some(posts) = posts(self.module, self.units, op)? else {
            return Ok(());
        };
        for &(_, beside) in self.meeting.iter().filter(|(copy, _)| *copy == op) {
            let Some(copies) = self::posts(self.module, self.units, beside)? else {
                continue;
            };
            let wait = (copies, value(state, Key::Done(copies)));
            if !self.has_waited(&wait) {
                self.wait(op, wait)?;
            }
        }
        let counter = Arg::Value(self.counter(posts)?);
        if UNITS.contains(&posts) {
            self.module.update_arg(op, "post", counter)?;
            if !waits.is_empty() {
                self.module.update_arg(op, "waits", Arg::List(waits))?;
            }
        } else {
            self.module.update_arg(op, "counter", counter)?;
        }
        self.done(op, posts, &accesses, state)
    }

    /// What `agent` waits for before it touches these slots, by counter: for what
    /// it reads the last write, for what it writes the last touch. The copies of
    /// one buffer and direction do not wait for each other.
    fn needed(
        &mut self,
        op: OpId,
        agent: Agent,
        accesses: &[&Access],
        state: &State,
    ) -> Result<IndexMap<Agent, Arg>> {
        let is_written_too = |read: &Access| {
            let mut writes = accesses.iter().filter(|a| a.writes);
            writes.any(|a| (a.buffer, &a.slot) == (read.buffer, &read.slot))
        };
        let of_others =
            |a: &&&Access| a.writes || self.written.contains(&a.buffer) && !is_written_too(a);
        let accesses: Vec<&Access> = accesses.iter().filter(of_others).copied().collect();
        let mut sources = vec![];
        for access in &accesses {
            for &copies in self.copies.get(&access.buffer).into_iter().flatten() {
                if copies != agent {
                    sources.push((copies, *access));
                }
            }
        }
        for unit in UNITS {
            sources.extend(accesses.iter().map(|&access| (unit, access)));
        }
        let mut needed = IndexMap::new();
        for (source, access) in sources {
            let counters = match UNITS.contains(&source) {
                // Its work is counted by the unit that ends it.
                true => UNITS.to_vec(),
                false => vec![source],
            };
            for posts in counters {
                let last = |slot| {
                    let key = Key::Slot {
                        writes: !access.writes,
                        agent: source,
                        buffer: access.buffer,
                        slot,
                        posts,
                    };
                    value(state, key)
                };
                let numbers = match &access.slot {
                    None => (0..access.slots).map(last).collect(),
                    Some(Arg::Int(slot)) => vec![last(*slot)],
                    Some(slot) => {
                        let mut number = last(access.slots - 1);
                        for other in (0..access.slots - 1).rev() {
                            number = self.choose(op, slot, other, last(other), number)?;
                        }
                        vec![number]
                    }
                };
                for number in numbers {
                    // Nothing raises the counter there.
                    if number == Arg::Int(0) {
                        continue;
                    }
                    let largest = needed.entry(posts).or_insert(Arg::Int(0));
                    *largest = self.larger(op, largest.clone(), number)?;
                }
            }
        }
        Ok(needed)
    }

    /// The state behind `op`, whose work `posts` counts.
    fn done(
        &mut self,
        op: OpId,
        posts: Agent,
        accesses: &[Access],
        state: &mut State,
    ) -> Result<()> {
        let done = match value(state, Key::Done(posts)) {
            Arg::Int(done) => Arg::Int(done + 1),
            done => self.compute(op, ops::ADDI, vec![done, Arg::Int(1)], "done")?,
        };
        state.insert(Key::Done(posts), done.clone());
        for access in accesses {
            for slot in 0..access.slots {
                for key in keys(access, slot, posts) {
                    let number = match &access.slot {
                        Some(Arg::Int(other)) if *other != slot => continue,
                        Some(computed @ Arg::Value(_)) => {
                            let before = value(state, key);
                            self.choose(op, computed, slot, done.clone(), before)?
                        }
                        _ => done.clone(),
                    };
                    state.insert(key, number);
                }
            }
        }
        Ok(())
    }

    /// `yes` if the computed slot is `number`, else `no`.
    fn choose(&mut self, op: OpId, slot: &Arg, number: i64, yes: Arg, no: Arg) -> Result<Arg> {
        if yes == no {
            return Ok(yes);
        }
        let args = vec![Arg::Str("eq".into()), slot.clone(), Arg::Int(number)];
        let is_it = self.compute(op, ops::CMPI, args, "eq")?;
        self.compute(op, ops::SELECT, vec![is_it, yes, no], "count")
    }

    /// The larger one of two counts.
    fn larger(&mut self, op: OpId, one: Arg, other: Arg) -> Result<Arg> {
        match (&one, &other) {
            (Arg::Int(one), Arg::Int(other)) => return Ok(Arg::Int(*one.max(other))),
            (Arg::Int(0), _) => return Ok(other),
            _ if one == other => return Ok(one),
            _ => {}
        }
        let args = vec![Arg::Str("sgt".into()), one.clone(), other.clone()];
        let is_larger = self.compute(op, ops::CMPI, args, "gt")?;
        self.compute(op, ops::SELECT, vec![is_larger, one, other], "count")
    }

    /// Has the CPU compute a number ahead of `op`, unless it has.
    fn compute(&mut self, op: OpId, target: Target, args: Vec<Arg>, name: &str) -> Result<Arg> {
        let computed = self.computed.last().into_iter().flatten();
        let mut equal = computed.filter(|(other, given, _)| (*other, given) == (target, &args));
        if let Some((_, _, result)) = equal.next() {
            return Ok(result.clone());
        }
        let point = self.module.inserting_before(op);
        let made = self.create(target, args.clone(), name)?;
        self.module.inserting_at(point);
        let result = Arg::Value(self.module[made].results[0]);
        if let Some(computed) = self.computed.last_mut() {
            computed.push((target, args, result.clone()));
        }
        Ok(result)
    }

    fn has_waited(&self, wait: &Wait) -> bool {
        self.waited.iter().flatten().any(|before| before == wait)
    }

    /// Has the CPU wait ahead of `op`.
    fn wait(&mut self, op: OpId, wait: Wait) -> Result<()> {
        let counter = Arg::Value(self.counter(wait.0)?);
        let point = self.module.inserting_before(op);
        self.create(ops::ASYNC_WAIT, vec![counter, wait.1.clone()], "wait")?;
        self.module.inserting_at(point);
        if let Some(waited) = self.waited.last_mut() {
            waited.push(wait);
        }
        Ok(())
    }

    /// The counter of an agent, made at the start of the kernel.
    fn counter(&mut self, agent: Agent) -> Result<ValueId> {
        if let Some(&counter) = self.counters.get(&agent) {
            return Ok(counter);
        }
        if self.counters.len() == INTRA_OP_COUNTER {
            return fail(format!("a kernel has {INTRA_OP_COUNTER} counters at most"));
        }
        let name = match agent {
            Agent::Matrix => "matrix_done".into(),
            Agent::Vector => "vector_done".into(),
            Agent::Load(buffer) => format!("{}_loaded", self.module[buffer].name),
            Agent::Store(buffer) => format!("{}_stored", self.module[buffer].name),
            Agent::Cpu => return fail("the CPU has no counter"),
        };
        // Behind those it has: its place among them is its number.
        let first = self.module[self.region].operations[2 * self.counters.len()];
        let point = self.module.inserting_before(first);
        let size = Arg::List(vec![]);
        let space = Arg::Str(Space::Register.to_string());
        let args = vec![size, Arg::Dtype(Dtype("int64".into())), space];
        let made = self.create(ops::ALLOC, args, &name)?;
        let counter = self.module[made].results[0];
        self.create(ops::FILL, vec![Arg::Value(counter), Arg::Int(0)], "fill")?;
        self.module.inserting_at(point);
        self.counters.insert(agent, counter);
        Ok(counter)
    }

    /// The unit of the dispatch `op` that `agent` stands for.
    fn unit(&self, op: OpId, agent: Agent) -> Result<String> {
        let units = buffers::units(&units_of(self.module, self.units, op)?);
        let is_it = |unit: &&&str| (**unit == VECTOR) == (agent == Agent::Vector);
        match units.iter().find(is_it) {
            Some(unit) => Ok(unit.to_string()),
            None => fail("it waits on a unit it does not use"),
        }
    }

    fn create(&mut self, target: Target, args: Vec<Arg>, name: &str) -> Result<OpId> {
        let none = IndexMap::new();
        self.module
            .create_node(target, args, none, vec![], vec![], name)
    }

    /// The operation that ends a region.
    fn last(&self, region: RegionId) -> OpId {
        let operations = &self.module[region].operations;
        *operations.last().expect("a region ends with a yield")
    }
}

/// The numbers that an access of `slot` changes.
fn keys(access: &Access, slot: i64, posts: Agent) -> impl Iterator<Item = Key> {
    let &Access {
        agent,
        buffer,
        writes,
        ..
    } = access;
    let touched = std::iter::once(false).chain(writes.then_some(true));
    touched.map(move |writes| Key::Slot {
        writes,
        agent,
        buffer,
        slot,
        posts,
    })
}

fn value(state: &State, key: Key) -> Arg {
    state.get(&key).cloned().unwrap_or(Arg::Int(0))
}
