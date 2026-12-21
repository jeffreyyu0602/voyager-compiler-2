//! Evaluate one Voyager program. Python supplies the dependency rows for each
//! distinct step and an ordered tree of runs of those steps. A row holds the
//! max-plus delay from every clock on entry to one clock on exit.
//! Revisit the walker alongside any change to step_program._run_applied
//! or _steady_advance, including when they record dispatch windows.
//!
//! The first eight i64 words of code are width, initial clock count, number
//! of row instructions, number of step-table words, root, epilogue step id,
//! short leaf repeat limit and steady-state probe limit. The rest is the row
//! instructions, step table and tree, in that order. Indices start at zero.
//! All cycle calculations use binary64. Only unreachable paths use -infinity.

use std::convert::TryFrom;
use std::mem::size_of;
use std::panic::catch_unwind;
use std::slice;

const FALLBACK: i64 = -1;
const INVALID: i64 = -2;
const NO_PATH: f64 = f64::NEG_INFINITY;
const EXACT_LIMIT: i64 = 1 << 53;
const MAX_DOUBLES: usize = 1 << 21;
const MAX_DEPTH: usize = 64;
type Checked<T> = Result<T, i64>;

fn index(word: i64) -> Checked<usize> {
    usize::try_from(word).map_err(|_| INVALID)
}

#[inline]
fn maximum(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

// The first n rows are the max-plus identity. Each instruction appends
// max(row[left] + delta[add], row[right]). Either add or right may be -1,
// omitting that operation. Inputs must refer to earlier rows.
fn build_rows(n: usize, ops: &[i64], delta: &[f64], rows: &mut [f64]) -> Checked<()> {
    for i in 0..n {
        rows[i * n + i] = 0.0;
    }
    for (i, op) in ops.chunks_exact(3).enumerate() {
        let (left, add, right) = (index(op[0])?, op[1], op[2]);
        let limit = n + i;
        if left >= limit || right < -1 || right >= limit as i64 || add < -1 {
            return Err(INVALID);
        }
        let (prior, free) = rows.split_at_mut(limit * n);
        let a = &prior[left * n..(left + 1) * n];
        let dest = &mut free[..n];
        if right == -1 {
            let value = *delta.get(index(add)?).ok_or(INVALID)?;
            for j in 0..n {
                dest[j] = a[j] + value;
            }
        } else {
            let b = &prior[right as usize * n..(right as usize + 1) * n];
            if add == -1 {
                for j in 0..n {
                    dest[j] = maximum(a[j], b[j]);
                }
            } else {
                let value = *delta.get(index(add)?).ok_or(INVALID)?;
                for j in 0..n {
                    dest[j] = maximum(a[j] + value, b[j]);
                }
            }
        }
    }
    Ok(())
}

// The table starts with one word offset for each step, including the
// prologue (0) and epilogue (last). A record gives two counts, followed
// by (clock, row) pairs and (key index, start row, end row) triples.
fn check_steps(steps: &[i64], last: usize, n: usize, rows: usize) -> Checked<()> {
    if last == 0 || last >= steps.len() {
        return Err(INVALID);
    }
    let mut pos = last + 1;
    for &offset in &steps[..=last] {
        if index(offset)? != pos || steps.len() - pos < 2 {
            return Err(INVALID);
        }
        let changes = index(steps[pos])?;
        let windows = index(steps[pos + 1])?;
        pos += 2;
        if changes > n || changes > (steps.len() - pos) / 2 {
            return Err(INVALID);
        }
        for pair in steps[pos..pos + changes * 2].chunks_exact(2) {
            if index(pair[0])? >= n || index(pair[1])? >= rows {
                return Err(INVALID);
            }
        }
        pos += changes * 2;
        if windows > (steps.len() - pos) / 3 {
            return Err(INVALID);
        }
        for triple in steps[pos..pos + windows * 3].chunks_exact(3) {
            if !(0..EXACT_LIMIT).contains(&triple[0])
                || index(triple[1])? >= rows
                || index(triple[2])? >= rows
            {
                return Err(INVALID);
            }
        }
        pos += windows * 3;
    }
    if pos != steps.len() {
        return Err(INVALID);
    }
    Ok(())
}

struct Schedule<'a> {
    n: usize,
    last: usize,
    small: usize,
    probe: usize,
    rows: &'a [f64],
    steps: &'a [i64],
    graph: &'a [i64],
    next: &'a mut [f64],
    windows: &'a mut [f64],
    found: usize,
    visits_left: usize,
}

impl Schedule<'_> {
    #[inline]
    fn reduce(&self, row: i64, state: &[f64]) -> Checked<f64> {
        let start = row as usize * self.n;
        let weights = &self.rows[start..start + self.n];
        let mut value = NO_PATH;
        for i in 0..self.n {
            value = maximum(value, weights[i] + state[i]);
        }
        if value != NO_PATH && value.abs() >= EXACT_LIMIT as f64 {
            return Err(FALLBACK);
        }
        Ok(value)
    }

    // Read all rows and dispatch windows from the same incoming state.
    fn step(&mut self, id: usize, state: &mut [f64], record: bool) -> Checked<()> {
        let p = self.steps[id] as usize;
        let changes = self.steps[p] as usize;
        let windows = self.steps[p + 1] as usize;
        let end = p + 2 + 2 * changes;
        if record {
            if windows > self.windows.len() / 3 - self.found {
                return Err(FALLBACK);
            }
            for triple in self.steps[end..end + 3 * windows].chunks_exact(3) {
                let i = 3 * self.found;
                self.windows[i] = triple[0] as f64;
                self.windows[i + 1] = self.reduce(triple[1], state)?;
                self.windows[i + 2] = self.reduce(triple[2], state)?;
                self.found += 1;
            }
        }
        let pairs = self.steps[p + 2..end].chunks_exact(2);
        for (i, pair) in pairs.clone().enumerate() {
            self.next[i] = self.reduce(pair[1], state)?;
        }
        for (i, pair) in pairs.enumerate() {
            state[pair[0] as usize] = self.next[i];
        }
        Ok(())
    }

    // A positive node is a step id. A negative node is the one's complement
    // of a graph offset containing a run count and (child, repeats) pairs.
    fn walk(
        &mut self,
        node: i64,
        state: &mut [f64],
        record: bool,
        stack: &mut [f64],
    ) -> Checked<()> {
        self.visits_left = self.visits_left.checked_sub(1).ok_or(FALLBACK)?;
        if node >= 0 {
            let id = index(node)?;
            if id == 0 || id >= self.last {
                return Err(INVALID);
            }
            return self.step(id, state, record);
        }
        let p = index(!node)?;
        let count = index(*self.graph.get(p).ok_or(INVALID)?)?;
        let runs = &self.graph[p + 1..];
        if count > runs.len() / 2 {
            return Err(INVALID);
        }
        if stack.len() < 2 * self.n {
            return Err(FALLBACK);
        }
        let (before, tail) = stack.split_at_mut(self.n);
        let (again, deeper) = tail.split_at_mut(self.n);
        for pair in runs[..2 * count].chunks_exact(2) {
            let child = pair[0];
            if child == node || pair[1] <= 0 {
                return Err(INVALID);
            }
            if pair[1] > EXACT_LIMIT {
                return Err(FALLBACK);
            }
            let repeats = index(pair[1])?;
            if repeats == 1 || (child >= 0 && repeats <= self.small) {
                for _ in 0..repeats {
                    self.walk(child, state, record, deeper)?;
                }
                continue;
            }
            // Follow step_program._run_applied. If it needs matrix powering,
            // restart the entire price in Python, including its matrix cache.
            let mut done = 0;
            while done < repeats {
                if done >= self.probe {
                    return Err(FALLBACK);
                }
                before.copy_from_slice(state);
                self.walk(child, state, record, deeper)?;
                done += 1;
                if done == repeats {
                    break;
                }
                let Some((advance, fixed)) = steady(before, state) else {
                    continue;
                };
                if fixed {
                    // Check that fixed clocks cannot affect moving outputs.
                    // This proof walk contributes no dispatch windows.
                    for i in 0..self.n {
                        again[i] = if before[i] == state[i] {
                            NO_PATH
                        } else {
                            before[i]
                        };
                    }
                    self.walk(child, again, false, deeper)?;
                    if (0..self.n).any(|i| {
                        let want = if before[i] == state[i] {
                            NO_PATH
                        } else {
                            state[i]
                        };
                        again[i] != want
                    }) {
                        continue;
                    }
                }
                let offset = (repeats - done) as f64 * advance;
                for i in 0..self.n {
                    if before[i] != state[i] {
                        state[i] += offset;
                        if state[i].abs() >= EXACT_LIMIT as f64 {
                            return Err(FALLBACK);
                        }
                    }
                }
                break;
            }
        }
        Ok(())
    }
}

// A run may jump only if reachability is unchanged, at least one clock
// moves, and all moving clocks advance by exactly the same positive amount.
fn steady(before: &[f64], after: &[f64]) -> Option<(f64, bool)> {
    let mut fixed = false;
    let mut advance = 0.0;
    for (&a, &b) in before.iter().zip(after) {
        if (a == NO_PATH) != (b == NO_PATH) {
            return None;
        }
        if a == NO_PATH {
            continue;
        }
        let gap = b - a;
        if gap == 0.0 {
            fixed = true;
        } else if gap < 0.0 || (advance != 0.0 && gap != advance) {
            return None;
        } else {
            advance = gap;
        }
    }
    (advance > 0.0).then_some((advance, fixed))
}

fn evaluate(code: &[i64], delta: &[f64], output: &mut [f64]) -> Checked<i64> {
    let [width, clocks, nops, nsteps, root, last, small, probe, data @ ..] = code else {
        return Err(INVALID);
    };
    let n = index(*width)?;
    let clocks = index(*clocks)?;
    let last = index(*last)?;
    let nops = index(*nops)?;
    let nsteps = index(*nsteps)?;
    if n == 0 || clocks > n || output.len() < n || (output.len() - n) % 3 != 0 {
        return Err(INVALID);
    }
    if n > 1024 || nops > MAX_DOUBLES / n {
        return Err(FALLBACK);
    }
    if data.len() < 3 * nops || nsteps > data.len() - 3 * nops {
        return Err(INVALID);
    }
    let (ops, tail) = data.split_at(3 * nops);
    let (steps, graph) = tail.split_at(nsteps);
    // One allocation covers the matrix, simultaneous updates and two
    // states per nested proof. Limit depth and total scratch independently.
    let depth = MAX_DEPTH.min(graph.len());
    let words = n * (n + nops + 1 + 2 * depth);
    if words > MAX_DOUBLES {
        return Err(FALLBACK);
    }
    check_steps(steps, last, n, n + nops)?;
    // Bound all intermediate additions before constructing the rows. The
    // negative adjustment for riding lead is an ordinary signed operand.
    let limit = EXACT_LIMIT as f64 / nops.max(1) as f64;
    if delta
        .iter()
        .any(|v| !v.is_finite() || v.abs() >= limit || v.fract() != 0.0)
    {
        return Err(FALLBACK);
    }
    let mut scratch = Vec::new();
    scratch.try_reserve_exact(words).map_err(|_| FALLBACK)?;
    scratch.resize(words, NO_PATH);
    let (rows, rest) = scratch.split_at_mut(n * (n + nops));
    let (next, stack) = rest.split_at_mut(n);
    build_rows(n, ops, delta, rows)?;
    let (state, windows) = output.split_at_mut(n);
    state.fill(NO_PATH);
    state[..clocks].fill(0.0);
    let record = !windows.is_empty();
    let mut schedule = Schedule {
        n,
        last,
        small: index(*small)?,
        probe: index(*probe)?,
        rows,
        steps,
        graph,
        next,
        windows,
        found: 0,
        // Bound expanded execution as well as encoded size and recursion.
        visits_left: 1 << 22,
    };
    schedule.step(0, state, record)?;
    schedule.walk(*root, state, record, stack)?;
    schedule.step(last, state, record)?;
    Ok(schedule.found as i64)
}

fn range<T>(ptr: *const T, len: usize) -> Checked<(usize, usize)> {
    let start = ptr as usize;
    if ptr.is_null()
        || start % std::mem::align_of::<T>() != 0
        || len > isize::MAX as usize / size_of::<T>()
    {
        return Err(INVALID);
    }
    let end = start.checked_add(len * size_of::<T>()).ok_or(INVALID)?;
    Ok((start, end))
}

/// Write the final state, then (key index, start, end) triples. Exactly
/// width output elements disable window collection. Return the number of
/// triples on success, -1 for exact Python fallback, -2 for invalid encoding
/// or an internal error. On any negative return discard the entire output.
///
/// # Safety
/// Lengths count elements. The caller owns three aligned, contiguous,
/// initialized buffers for the duration of the call. The inputs must remain
/// immutable and the output must be exclusively writable. An empty delta
/// buffer may be null. The caller validates returned key indices against
/// its Python dispatch table before publishing any windows.
#[no_mangle]
pub unsafe extern "C" fn voyager_schedule_v1(
    code: *const i64,
    ncode: usize,
    delta: *const f64,
    ndelta: usize,
    out: *mut f64,
    nout: usize,
) -> i64 {
    catch_unwind(|| {
        let (low, high) = range(out, nout)?;
        let delta_range = if ndelta == 0 {
            (0, 0)
        } else {
            range(delta, ndelta)?
        };
        for (a, b) in [range(code, ncode)?, delta_range] {
            if a < high && low < b {
                return Err(INVALID);
            }
        }
        // Only the caller can guarantee the validity and lifetimes of the
        // allocations. Sizes, alignment and output overlap were checked above.
        let code = unsafe { slice::from_raw_parts(code, ncode) };
        let delta = if ndelta == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(delta, ndelta) }
        };
        let output = unsafe { slice::from_raw_parts_mut(out, nout) };
        evaluate(code, delta, output)
    })
    .unwrap_or(Err(INVALID))
    .unwrap_or_else(|status| status)
}
