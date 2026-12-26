//! Walks the steps of a loop that repeat only once. A class stands for all that
//! can tell the steps of a loop apart: which branches run, how much is moved and
//! by how much what is waited for grows. It bounds how many steps may be skipped,
//! whatever the schedule looks like. One more period is always walked behind
//! them, and must be as the ones before, before a skip reaches the report.
use super::*;
use resources::{Recipe, Skip, Stamp, Totals, Trace};
use std::collections::VecDeque;

const MAX_PERIOD: usize = 1 << 16;
/// The steps of a shorter loop are walked.
const MIN_TRIPS: usize = 5;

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
    /// None for a loop whose steps cannot be told without running them.
    pub(super) fn of(module: &Module, op: &Operation, numbers: &Numbers) -> Result<Option<Self>> {
        let trips = steps(op)?.count();
        let body = op.regions[0];
        let inside = module.walk(body);
        if trips < MIN_TRIPS || inside.iter().any(|&op| module[op].target == ops::FOR) {
            return Ok(None);
        }
        let (step, given) = split(&module[body].arguments)?;
        let mut numbers = numbers.clone();
        let Some(mut before) = known(&numbers, given)? else {
            return Ok(None);
        };
        let mut classes = HashMap::new();
        let (mut ids, mut carried) = (vec![], vec![before.clone()]);
        let mut waited: Vec<i64> = vec![];
        for index in steps(op)? {
            numbers.set(step, Some(Number::Index(index)));
            let mut key = vec![];
            let mut waits = vec![];
            if !control(module, body, &mut numbers, &mut key, &mut waits)? {
                return Ok(None);
            }
            numbers.bind(given, &given_at_end(module, body)?)?;
            let Some(next) = known(&numbers, given)? else {
                return Ok(None);
            };
            // By how much each number grows. The first step has none before it.
            let grows = |now: &[i64], before: &[i64]| -> Vec<i64> {
                now.iter().zip(before).map(|(a, b)| a - b).collect()
            };
            key.push(waited.len() as i64);
            key.extend(grows(&waits, &waited));
            key.extend(grows(&next, &before));
            waited = waits;
            before = next.clone();
            carried.push(next);
            let new = classes.len();
            ids.push(*classes.entry(key).or_insert(new));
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

/// Follows one step: `key` gets the branches it takes and what its copies move,
/// `waits` the numbers it waits for. False if that is not known.
fn control(
    module: &Module,
    region: RegionId,
    numbers: &mut Numbers,
    key: &mut Vec<i64>,
    waits: &mut Vec<i64>,
) -> Result<bool> {
    for &op in &module[region].operations {
        let operation = &module[op];
        match operation.target {
            ops::IF => {
                let Some(holds) = numbers.get(operation.arg("condition")?)? else {
                    return Ok(false);
                };
                let branch = usize::from(!holds.holds()?);
                key.push(branch as i64);
                if let Some(&region) = operation.regions.get(branch) {
                    if !control(module, region, numbers, key, waits)? {
                        return Ok(false);
                    }
                    numbers.bind(&operation.results, &given_at_end(module, region)?)?;
                }
            }
            ops::ASYNC_LOAD | ops::ASYNC_STORE => key.extend(moved(module, op, numbers)?),
            ops::ASYNC_WAIT => waits.push(numbers.index(operation.arg("threshold")?)?),
            ops::DISPATCH => {
                for (_, _, count) in operation.arg::<Vec<(&str, ValueId, &Arg)>>("waits")? {
                    waits.push(numbers.index(count)?);
                }
            }
            _ => numbers.compute(module, op)?,
        }
    }
    Ok(true)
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
        self.schedule.state.trace = Some(Trace {
            base,
            words: vec![],
        });
        let module = self.module;
        self.step(&module[op], nth)?;
        let trace = self.schedule.state.trace.take();
        let mut key = trace.map(|trace| trace.words).unwrap_or_default();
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
                let events = std::mem::take(&mut self.schedule.state.events);
                let mut checkpoint = self.schedule.state.clone();
                checkpoint.events = events;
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
                        template: finder.history[n - p].first as usize..checkpoint.eid as usize,
                        delta,
                    });
                    checkpoint.events.append(&mut state.events);
                    state.events = checkpoint.events;
                    finder.history.extend(verified);
                    i = landing + p;
                    break;
                }
                *state = checkpoint;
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
