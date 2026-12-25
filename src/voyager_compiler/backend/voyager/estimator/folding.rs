//! Exact steady-state folding for counted loops. A class describes all
//! branch predicates and clipped extents. It bounds a skip independently
//! of the scheduling trace. One more period is always walked to verify the
//! extrapolated state before a skip can reach the report.

use super::*;
use resources::{Stamp, Totals, Trace};
use std::collections::{HashMap, VecDeque};

const MAX_PERIOD: usize = 1 << 16;

// Evaluate just the integer control flow. Two iterations can share a
// schedule only if they take the same branches and transfer the same
// amounts. Save the carries so a jump does not approximate the loop IV.
fn control(body: &[Cmd], slots: &mut [Scalar], key: &mut Vec<i64>) -> Option<()> {
    for cmd in body {
        match cmd {
            Cmd::Calc(c) => c.run(slots).ok()?,
            Cmd::If(b) => {
                let side = usize::from(!slots[b.pred?].truth());
                key.push(side as i64);
                let arm = &b.arms[side];
                control(&arm.body, slots, key)?;
                for (&out, &v) in b.outputs.iter().zip(&arm.yields) {
                    slots[out] = slots[v];
                }
            }
            Cmd::Dma(t) => key.push(t.bytes(slots).ok()?),
            Cmd::Loop(_) => return None,
            _ => {}
        }
    }
    Some(())
}
pub(super) struct Classes {
    ids: Vec<usize>,
    carried: Vec<i64>,
    multiple: usize,
}
impl Classes {
    pub(super) fn build(l: &Counted, slots: &[Scalar], initial: &[Scalar]) -> Option<Self> {
        if l.trips < 5 || l.block.body.iter().any(|x| matches!(x, Cmd::Loop(_))) {
            return None;
        }
        // Only unchanged, affine and predicated affine arguments are
        // foldable. In particular, a carried slot writer selected from
        // several counters is not an induction variable.
        let defs: HashMap<_, _> = l
            .block
            .body
            .iter()
            .filter_map(|cmd| match cmd {
                Cmd::Calc(c) => Some((c.dst, &c.input)),
                _ => None,
            })
            .collect();
        for (&arg, &out) in l.args.iter().zip(&l.block.yields) {
            let constant = |s: &Slot| !l.args.contains(s) && !defs.contains_key(s);
            let increments = |s| match defs.get(&s) {
                Some(Expr::Of(Arithmetic::Add, [a, b, _])) => {
                    (*a == arg && constant(b)) || (*b == arg && constant(a))
                }
                _ => false,
            };
            if arg == out || increments(out) {
                continue;
            }
            match defs.get(&out) {
                Some(Expr::Of(Arithmetic::Select, [_, x, y]))
                    if (*y == arg && increments(*x)) || (*x == arg && increments(*y)) => {}
                _ => return None,
            }
        }
        let mut values = slots.to_vec();
        let mut classes = HashMap::new();
        let mut key = Vec::new();
        let mut ids = Vec::new();
        let mut carried = initial
            .iter()
            .map(|v| v.integer().ok())
            .collect::<Option<Vec<_>>>()?;
        for i in 0..l.trips {
            let start = i * initial.len();
            for (&a, &v) in l.args.iter().zip(&carried[start..]) {
                values[a] = Scalar::Int(v)
            }
            key.clear();
            control(&l.block.body, &mut values, &mut key)?;
            for (j, &s) in l.block.yields.iter().enumerate() {
                let v = values[s].integer().ok()?;
                key.push(v.checked_sub(carried[start + j])?);
                carried.push(v);
            }
            let id = classes.len();
            ids.push(if let Some(&k) = classes.get(&key) {
                k
            } else {
                classes.insert(key.clone(), id);
                id
            });
        }
        Some(Self {
            multiple: Self::period(&ids),
            ids,
            carried,
        })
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
    fn recipe(&self, p: usize, state: &Resources) -> Option<resources::Recipe> {
        let n = self.history.len();
        if n < 2 * p || (n - p..n).any(|i| self.history[i].key != self.history[i - p].key) {
            return None;
        }
        state.recipe(&self.history[n - p - 1].stamp, &self.history[n - 1].stamp)
    }
}

impl Walk<'_> {
    fn observed(&mut self, l: &Counted, i: usize, carried: &mut [Scalar]) -> Result<Step, String> {
        let base = self.state.clocks[0];
        let before = carried.to_vec();
        let first = self.state.eid;
        self.state.trace = Some(Trace {
            base,
            words: Vec::new(),
        });
        self.iteration(l, i, carried)?;
        let mut key = self.state.trace.take().ok_or("missing period trace")?.words;
        let clock = self.state.clocks[0];
        key.push(clock - base);
        for (a, b) in carried.iter().zip(before) {
            key.push(
                a.integer().map_err(|_| "noninteger carry")?
                    - b.integer().map_err(|_| "noninteger carry")?,
            );
        }
        Ok(Step {
            key,
            clock,
            first,
            stamp: self.state.stamp(),
            totals: self.state.totals,
        })
    }
    pub(super) fn folded(
        &mut self,
        l: &Counted,
        carried: &mut [Scalar],
        classes: Classes,
    ) -> Result<(), String> {
        let mut f = Finder::default();
        let mut i = 0;
        while i < l.trips {
            let entry = self.observed(l, i, carried)?;
            i += 1;
            let Some(p) = f.push(entry, classes.multiple) else {
                continue;
            };
            if l.trips - i < 3 * p {
                continue;
            }
            let cap = f.cap.get(&p).copied().unwrap_or(usize::MAX);
            if cap == 0 {
                f.reject(p);
                continue;
            }
            let Some(recipe) = f.recipe(p, &self.state) else {
                f.reject(p);
                continue;
            };
            let wanted = cap.min((l.trips - i) / p - 2);
            let allowed = classes.allowed(i, p, (wanted + 1) * p);
            let mut repeats = wanted.min((allowed / p).saturating_sub(1));
            if repeats < wanted {
                f.cap.insert(p, 0);
                if repeats < 4 {
                    f.reject(p);
                    continue;
                }
            }
            let n = f.history.len();
            let last = &f.history[n - 1];
            let delta = last.totals.difference(&f.history[n - p - 1].totals);
            // A speculative period must be retained until its complete
            // trace and all clocks and posts have been checked.
            loop {
                let events = std::mem::take(&mut self.state.events);
                let mut checkpoint = self.state.clone();
                checkpoint.events = events;
                self.state.advance(&recipe, repeats as i64);
                self.state.totals.advance(&delta, repeats as i64);
                let landing = i + p * repeats;
                let mut trial: Vec<_> = classes.carried
                    [landing * carried.len()..(landing + 1) * carried.len()]
                    .iter()
                    .copied()
                    .map(Scalar::Int)
                    .collect();
                let mut verified = Vec::with_capacity(p);
                for j in 0..p {
                    let step = self.observed(l, landing + j, &mut trial)?;
                    if step.key != f.history[n - p + j].key {
                        break;
                    }
                    verified.push(step);
                }
                if verified.len() == p
                    && self
                        .state
                        .confirms(&last.stamp, &recipe, repeats as i64 + 1)
                {
                    let stats = self.state.loops.get_mut(&l.node).unwrap();
                    stats.walked -= p * repeats;
                    stats.skipped += p * repeats;
                    stats.period = p;
                    stats.shift = recipe.shift;
                    self.state.skips.push(Skip {
                        node: l.node,
                        first: i,
                        period: p,
                        repeats,
                        shift: recipe.shift,
                        start: last.clock,
                        template: f.history[n - p].first as usize..checkpoint.eid as usize,
                        delta,
                    });
                    checkpoint.events.append(&mut self.state.events);
                    self.state.events = checkpoint.events;
                    f.history.extend(verified);
                    carried.copy_from_slice(&trial);
                    i = landing + p;
                    break;
                }
                self.state = checkpoint;
                repeats -= 1;
                f.cap.insert(p, repeats);
                if repeats == 0 {
                    f.reject(p);
                    break;
                }
            }
        }
        Ok(())
    }
}
