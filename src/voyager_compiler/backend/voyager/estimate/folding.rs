//! Walks the steps of a loop that repeat only once. A class stands for all that
//! can tell the steps of a loop apart: which branches run, how much is moved and
//! what is waited for. It bounds how many steps may be skipped,
//! whatever the schedule looks like. One more period is always walked behind
//! them, and must be as the ones before, before a skip reaches the report.
use super::*;
use crate::codegen::ir::module::Type;
use resources::{Raise, Recipe, Skip, Stamp, Totals, Trace};
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;

const MAX_PERIOD: usize = 1 << 16;
/// The steps of a shorter loop are walked.
const MIN_TRIPS: usize = 5;

/// How many steps tell that those of a loop with even numbers are alike.
const PROBED: usize = 8;

/// What tells the steps of a loop apart.
pub(super) struct Classes {
    /// By step, its class.
    ids: Vec<usize>,
    /// By step, what the loop carries into it; and behind the last one.
    carried: Vec<Vec<i64>>,
    /// The steps after which the classes repeat.
    multiple: usize,
}

impl Classes {
    /// None for a loop whose steps cannot be told without running them, and for one with
    /// others in it unless `folds_all`.
    pub(super) fn of(
        module: &Module,
        op: &Operation,
        numbers: &Numbers,
        posts: &BTreeMap<i64, Vec<Raise>>,
        folds_all: bool,
    ) -> Result<Option<Self>> {
        let trips = steps(op)?.count();
        let inside = module.walk(op.regions[0]).into_iter();
        let loops = inside.filter(|&op| module[op].target == ops::FOR);
        let mut bodies: Vec<_> = loops.map(|op| module[op].regions[0]).collect();
        if trips < MIN_TRIPS || !bodies.is_empty() && !folds_all {
            return Ok(None);
        }
        bodies.push(op.regions[0]);
        bodies.retain(|&body| is_even(module, body));
        let mut teller = Teller {
            module,
            posts,
            even: bodies.into(),
            key: vec![],
            raised: HashMap::new(),
            waited: HashMap::new(),
        };
        let Some(told) = teller.tell_steps(op, &mut numbers.clone())? else {
            return Ok(None);
        };
        let mut classes = HashMap::new();
        let mut ids = vec![];
        for key in told.keys {
            let new = classes.len();
            ids.push(*classes.entry(key).or_insert(new));
        }
        let mut carried = told.carried;
        if let (Some(&last), true) = (ids.last(), ids.len() < trips) {
            let line = Line::through(&carried, ids.len());
            carried.extend((ids.len() + 1..=trips).map(|nth| line.at(nth)));
            ids.resize(trips, last);
        }
        Ok(Some(Self {
            multiple: Self::period(&ids),
            ids,
            carried,
        }))
    }

    fn period(ids: &[usize]) -> usize {
        let n = ids.len();
        let k = n / 3;
        for p in 1..=MAX_PERIOD.min(n / 8) {
            if ids[k] != ids[k + p] {
                continue;
            }
            let len = (32 * p).max(1024).min(n - k - p);
            if ids[k..k + len] != ids[k + p..k + p + len] {
                continue;
            }
            let start = p.max(32);
            if n - 2 * p <= start {
                break;
            }
            if ids[start..n - 2 * p] == ids[start + p..n - p] {
                return p;
            }
        }
        1
    }
    fn allowed(&self, start: usize, p: usize, n: usize) -> usize {
        if self.ids.is_empty() {
            return n;
        }
        (0..n)
            .find(|&i| self.ids[start + i] != self.ids[start + i - p])
            .unwrap_or(n)
    }
}

/// The first steps of a loop. All behind them are as the last one of these, and what they
/// carry on rises as evenly.
struct Told {
    keys: Vec<Vec<i64>>,
    /// What the loop carries into each of them, and behind the last one.
    carried: Vec<Vec<i64>>,
}

/// Numbers that rise by the same amounts from step to step.
struct Line {
    from: usize,
    /// At `from`, and what is added on each step.
    numbers: Vec<(i64, i64)>,
}

impl Line {
    /// The one through what is carried into the step `nth` and into the one ahead of it.
    fn through(carried: &[Vec<i64>], nth: usize) -> Self {
        let both = carried[nth].iter().zip(&carried[nth - 1]);
        Self {
            from: nth,
            numbers: both.map(|(now, before)| (*now, now - before)).collect(),
        }
    }

    fn at(&self, nth: usize) -> Vec<i64> {
        let steps = nth as i64 - self.from as i64;
        let numbers = self.numbers.iter();
        numbers.map(|(from, rise)| from + rise * steps).collect()
    }
}

/// Whether each number in a loop is a sum of multiples of the step and of what the loop
/// carries, and all steps do the same operations. If a step then raises all that is
/// carried by as much as the step before, so do all behind it, and each number changes
/// by the same amount from step to step. Which of two such numbers is larger changes once
/// at most, so it stays if it is the same on the last step.
fn is_even(module: &Module, body: RegionId) -> bool {
    let is_index = |&value: &ValueId| module[value].typ == Type::Index;
    if !module[body].arguments.iter().all(is_index) {
        return false;
    }
    // The numbers that are not the same on every step.
    let mut varying: HashSet<ValueId> = module[body].arguments.iter().copied().collect();
    for &op in &module[body].operations {
        let operation = &module[op];
        let varies = |arg: &&Arg| matches!(arg, Arg::Value(value) if varying.contains(value));
        let count = operation.args.iter().filter(varies).count();
        let is_number = |&value: &ValueId| matches!(module[value].typ, Type::Index | Type::Bool);
        let stays_even = match operation.target {
            ops::DISPATCH | ops::ADDI | ops::SUBI | ops::SELECT => true,
            ops::ASYNC_LOAD | ops::ASYNC_STORE => false,
            _ if !operation.regions.is_empty() => false,
            ops::MULI => count < 2,
            ops::CMPI => count == 0 || is_order(operation),
            _ => count == 0 || !operation.results.iter().any(is_number),
        };
        if !stays_even {
            return false;
        }
        if count > 0 {
            varying.extend(operation.results.iter().filter(|value| is_number(value)));
        }
    }
    true
}

/// Whether a comparison tells which of two numbers is larger, and not whether they are
/// equal.
fn is_order(op: &Operation) -> bool {
    op.arg("predicate")
        .is_ok_and(|predicate: &str| !["eq", "ne"].contains(&predicate))
}

/// The numbers of values, None if one is not known.
fn known(numbers: &Numbers, values: &[ValueId]) -> Result<Option<Vec<i64>>> {
    let mut known = vec![];
    for &value in values {
        match numbers.get(&Arg::Value(value))? {
            Some(Number::Index(index)) => known.push(index),
            Some(Number::Bool(holds)) => known.push(i64::from(holds)),
            None => return Ok(None),
        }
    }
    Ok(Some(known))
}

/// Tells what the steps of a loop do, one after another, but for when.
#[derive(Clone)]
struct Teller<'a> {
    module: &'a Module,
    /// The raises of each counter ahead of the loop.
    posts: &'a BTreeMap<i64, Vec<Raise>>,
    /// The bodies of the loops whose numbers are even.
    even: Rc<[RegionId]>,
    /// Of a step: the branches it takes, what its copies move, and the raises it
    /// waits for. One in the loop is told by how far back it lies, one ahead of the
    /// loop by how much further on it is than the last time.
    key: Vec<i64>,
    /// How often the loop has raised each counter so far.
    raised: HashMap<ValueId, i64>,
    /// The raise that each wait was for the last time, by its place in an operation.
    waited: HashMap<(OpId, usize), i64>,
}

impl Teller<'_> {
    /// Follows a loop, from what `numbers` has it carry into its first step. Of one with
    /// even numbers a few steps stand for all. None if a number in it is not known.
    fn tell_steps(&mut self, op: &Operation, numbers: &mut Numbers) -> Result<Option<Told>> {
        let body = op.regions[0];
        let (_, given) = split(&self.module[body].arguments)?;
        let Some(first) = known(numbers, given)? else {
            return Ok(None);
        };
        let indices: Vec<i64> = steps(op)?.collect();
        let trips = indices.len();
        let is_even = trips > PROBED && self.even.contains(&body);
        let raised = self.raised.clone();
        let around = std::mem::take(&mut self.key);
        let mut told = Told {
            keys: vec![],
            carried: vec![first],
        };
        while told.keys.len() < trips {
            let nth = told.keys.len();
            let is_steady = (3..PROBED).contains(&nth) && told.keys[nth - 1] == told.keys[nth - 2];
            if is_even && is_steady {
                // Waits for what lies ahead of the loop do so on all steps if they do on
                // the last one.
                let line = Line::through(&told.carried, nth);
                let mut last = self.clone();
                for (counter, count) in &mut last.raised {
                    let each = (*count - raised.get(counter).unwrap_or(&0)) / nth as i64;
                    *count += each * (trips - 2 - nth) as i64;
                }
                let mut end = None;
                for nth in [trips - 2, trips - 1] {
                    end = last.tell(body, numbers, indices[nth], &line.at(nth))?;
                }
                if end.is_some_and(|(key, _)| key == told.keys[nth - 1]) {
                    *self = last;
                    break;
                }
            }
            let Some((key, next)) = self.tell(body, numbers, indices[nth], &told.carried[nth])?
            else {
                return Ok(None);
            };
            told.keys.push(key);
            told.carried.push(next);
        }
        self.key = around;
        Ok(Some(told))
    }

    /// The key of a step and what it carries on.
    #[allow(clippy::type_complexity)]
    fn tell(
        &mut self,
        body: RegionId,
        numbers: &mut Numbers,
        index: i64,
        before: &[i64],
    ) -> Result<Option<(Vec<i64>, Vec<i64>)>> {
        let module = self.module;
        let (step, given) = split(&module[body].arguments)?;
        numbers.set(step, Some(Number::Index(index)));
        if self.even.contains(&body) {
            // It is not always the step behind the last one.
            for (&value, &number) in given.iter().zip(before) {
                numbers.set(value, Some(Number::Index(number)));
            }
        }
        if !self.follow(body, numbers)? {
            return Ok(None);
        }
        numbers.bind(given, &given_at_end(module, body)?)?;
        let Some(next) = known(numbers, given)? else {
            return Ok(None);
        };
        let mut key = std::mem::take(&mut self.key);
        key.extend(next.iter().zip(before).map(|(a, b)| a - b));
        Ok(Some((key, next)))
    }

    /// Follows a region in a step. False if a number in it is not known.
    fn follow(&mut self, region: RegionId, numbers: &mut Numbers) -> Result<bool> {
        let module = self.module;
        for &op in &module[region].operations {
            let operation = &module[op];
            match operation.target {
                ops::IF => {
                    let Some(holds) = numbers.get(operation.arg("condition")?)? else {
                        return Ok(false);
                    };
                    let branch = usize::from(!holds.holds()?);
                    self.key.push(branch as i64);
                    if let Some(&region) = operation.regions.get(branch) {
                        if !self.follow(region, numbers)? {
                            return Ok(false);
                        }
                        numbers.bind(&operation.results, &given_at_end(module, region)?)?;
                    }
                }
                ops::FOR => {
                    let (_, carried) = split(&module[operation.regions[0]].arguments)?;
                    numbers.end_last(operation)?;
                    numbers.bind(carried, &operation.arg::<Vec<&Arg>>("init_args")?)?;
                    let Some(told) = self.tell_steps(operation, numbers)? else {
                        return Ok(false);
                    };
                    self.key.push(steps(operation)?.count() as i64);
                    self.key.push(told.keys.len() as i64);
                    self.key.extend(told.keys.into_iter().flatten());
                    for (&result, &last) in operation.results.iter().zip(carried) {
                        let last = numbers.get(&Arg::Value(last))?;
                        numbers.set(result, last);
                    }
                }
                ops::ASYNC_LOAD | ops::ASYNC_STORE => {
                    self.key.extend(moved(module, op, numbers)?);
                    self.raise(operation.arg("counter")?);
                }
                ops::ASYNC_WAIT => {
                    let count = numbers.index(operation.arg("threshold")?)?;
                    self.wait((op, 0), operation.arg("counter")?, count);
                }
                ops::DISPATCH => {
                    let waits: Vec<(&str, ValueId, &Arg)> = operation.arg("waits")?;
                    for (place, (_, counter, count)) in waits.into_iter().enumerate() {
                        self.wait((op, place), counter, numbers.index(count)?);
                    }
                    self.raise(operation.arg("post")?);
                }
                _ => {
                    numbers.compute(module, op)?;
                    if operation.target == ops::CMPI && self.even.contains(&region) {
                        let holds = numbers.get(&Arg::Value(operation.results[0]))?;
                        self.key.push(i64::from(holds == Some(Number::Bool(true))));
                    }
                }
            }
        }
        Ok(true)
    }

    fn raise(&mut self, counter: Option<ValueId>) {
        if let Some(counter) = counter {
            *self.raised.entry(counter).or_default() += 1;
        }
    }

    fn wait(&mut self, place: (OpId, usize), counter: ValueId, count: i64) {
        let ahead = self.posts.get(&(counter.index() as i64));
        let ahead = ahead.map_or(0, |raises| raises.len() as i64);
        let told = match count > ahead {
            true => count - ahead - self.raised.get(&counter).unwrap_or(&0),
            false => count - self.waited.insert(place, count).unwrap_or(0),
        };
        self.key.extend([i64::from(count > ahead), told]);
    }
}

struct Step {
    key: Vec<i64>,
    stamp: Stamp,
    totals: Totals,
    first: i64,
    clock: i64,
}

#[derive(Default)]
struct Finder {
    history: VecDeque<Step>,
    // Verification steps are retained for snapshots, but are not
    // candidates in the subsequent period search.
    keys: VecDeque<usize>,
    runs: HashMap<usize, usize>,
    rejected: HashMap<usize, usize>,
    cap: HashMap<usize, usize>,
    seen: usize,
}
impl Finder {
    fn push(&mut self, entry: Step, multiple: usize) -> Option<usize> {
        let mut h = std::hash::DefaultHasher::new();
        use std::hash::{Hash, Hasher};
        entry.key.hash(&mut h);
        let id = h.finish() as usize;
        self.history.push_back(entry);
        while self.history.len() > 2 * MAX_PERIOD + 1 {
            self.history.pop_front();
        }
        self.seen += 1;
        self.keys.push_back(id);
        if self.keys.len() > MAX_PERIOD + 1 {
            self.keys.pop_front();
        }
        let n = self.keys.len() - 1;
        let mut best = None;
        let mut p = multiple;
        while p <= n {
            if self.keys[n - p] == id {
                let matched = self.runs.entry(p).or_default();
                *matched += 1;
                if best.is_none()
                    && *matched >= p
                    && self.rejected.get(&p).copied().unwrap_or(0) < self.seen
                {
                    best = Some(p);
                }
            } else {
                self.runs.remove(&p);
            }
            p += multiple;
        }
        best
    }
    fn reject(&mut self, p: usize) {
        self.rejected.insert(p, self.seen + p);
    }
    fn recipe(&self, p: usize, state: &Resources) -> Option<Recipe> {
        let n = self.history.len();
        if n < 2 * p || (n - p..n).any(|i| self.history[i].key != self.history[i - p].key) {
            return None;
        }
        state.recipe(&self.history[n - p - 1].stamp, &self.history[n - 1].stamp)
    }
}

impl Walk<'_> {
    fn carried(&self, op: OpId) -> &[ValueId] {
        &self.module[self.module[op].regions[0]].arguments[1..]
    }

    fn carry(&mut self, op: OpId, numbers: &[i64]) {
        for (value, &number) in self.carried(op).to_vec().into_iter().zip(numbers) {
            self.numbers.set(value, Some(Number::Index(number)));
        }
    }

    fn observed(&mut self, op: OpId, nth: usize, classes: &Classes) -> Result<Step> {
        let base = self.schedule.state.clock[CPU];
        let first = self.schedule.state.eid;
        let own = Trace {
            base,
            words: vec![],
        };
        let around = self.schedule.state.trace.replace(own);
        let module = self.module;
        self.step(&module[op], nth)?;
        let trace = self.schedule.state.trace.take();
        let mut key = trace.map(|trace| trace.words).unwrap_or_default();
        // The step of a loop around this one has all that happens here.
        self.schedule.state.trace = around.map(|mut around| {
            around.words.push(base - around.base);
            around.words.extend(&key);
            around
        });
        let state = &mut self.schedule.state;
        let clock = state.clock[CPU];
        key.push(clock - base);
        let (before, after) = (&classes.carried[nth], &classes.carried[nth + 1]);
        key.extend(after.iter().zip(before).map(|(a, b)| a - b));
        Ok(Step {
            key,
            clock,
            first,
            stamp: state.stamp(),
            totals: state.totals,
        })
    }

    /// Runs a loop, and skips what repeats.
    pub(super) fn folded(&mut self, op: OpId, classes: Classes) -> Result<()> {
        let trips = classes.ids.len();
        let mut finder = Finder::default();
        let mut i = 0;
        while i < trips {
            let step = self.observed(op, i, &classes)?;
            i += 1;
            let Some(p) = finder.push(step, classes.multiple) else {
                continue;
            };
            if trips - i < 3 * p {
                continue;
            }
            let cap = finder.cap.get(&p).copied().unwrap_or(usize::MAX);
            if cap == 0 {
                finder.reject(p);
                continue;
            }
            let Some(recipe) = finder.recipe(p, &self.schedule.state) else {
                finder.reject(p);
                continue;
            };
            let wanted = cap.min((trips - i) / p - 2);
            let allowed = classes.allowed(i, p, (wanted + 1) * p);
            let mut repeats = wanted.min((allowed / p).saturating_sub(1));
            if repeats < wanted {
                finder.cap.insert(p, 0);
                if repeats < 4 {
                    finder.reject(p);
                    continue;
                }
            }
            let n = finder.history.len();
            let last = &finder.history[n - 1];
            let delta = last.totals.difference(&finder.history[n - p - 1].totals);
            // The period behind the skip is kept only once its trace, all clocks
            // and all counters are as expected.
            loop {
                let checkpoint = self.schedule.state.checkpoint(&recipe);
                self.schedule.state.advance(&recipe, repeats as i64);
                self.schedule.state.totals.advance(&delta, repeats as i64);
                let landing = i + p * repeats;
                self.carry(op, &classes.carried[landing]);
                let mut verified = Vec::with_capacity(p);
                for j in 0..p {
                    let step = self.observed(op, landing + j, &classes)?;
                    if step.key != finder.history[n - p + j].key {
                        break;
                    }
                    verified.push(step);
                }
                let state = &mut self.schedule.state;
                let is_right =
                    verified.len() == p && state.confirms(&last.stamp, &recipe, repeats as i64 + 1);
                if is_right {
                    if let Some(around) = &mut state.trace {
                        around
                            .words
                            .extend([p as i64, repeats as i64, recipe.shift]);
                    }
                    if let Some(stats) = state.loops.get_mut(&op.index()) {
                        stats.walked -= p * repeats;
                        stats.skipped += p * repeats;
                        stats.period = p;
                        stats.shift = recipe.shift;
                    }
                    state.skips.push(Skip {
                        node: op.index(),
                        first: i,
                        period: p,
                        repeats,
                        shift: recipe.shift,
                        start: last.clock,
                        template: finder.history[n - p].first as usize
                            ..checkpoint.state.eid as usize,
                        delta,
                    });
                    state.go_on(checkpoint);
                    finder.history.extend(verified);
                    i = landing + p;
                    break;
                }
                state.go_back(checkpoint);
                self.carry(op, &classes.carried[i]);
                repeats -= 1;
                finder.cap.insert(p, repeats);
                if repeats == 0 {
                    finder.reject(p);
                    break;
                }
            }
        }
        Ok(())
    }
}
