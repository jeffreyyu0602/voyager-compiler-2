//! A bank serves one beat per cycle. Measure concurrent requests on the
//! first timeline and add the mean excess to both streams once.
use super::product::Unit;
use super::timing::Busy;
use super::{ArrayPrice, Layout, Phase, Phases};
use crate::backend::voyager::hardware::{ceil, VECTOR_LAUNCH_CYCLES};
use crate::codegen::plan::*;

/// Whether two units can come to one bank at a time.
pub(super) fn possible(plan: &Plan, layout: &Layout, phases: Phases) -> bool {
    if layout.groups.is_empty() {
        return false;
    }
    let Some([_, body, ride]) = phases.array else {
        let units = layout.product.as_ref().map(|product| product.unit);
        return units.is_some_and(|unit| unit != Unit::Vector)
            && plan.passes.iter().any(|pass| pass.units.product.is_none());
    };
    layout.groups.iter().any(|g| {
        let uses = |phase: &Phase| g.iter().any(|&i| phase.words[i] > 0.);
        uses(body)
            && (phases.beside.list.iter().any(uses)
                || uses(ride) && g.iter().any(|&i| body.words[i] > 0. && ride.words[i] == 0.))
    })
}

// Members of a group are contiguous. Slot 1 starts on the next bank
// boundary after the entire group, including its one-slot members. A bank
// holding none of the dispatch's buffers is never shared: it stays at
// minus infinity, which no other dispatch's beats can raise.
fn loads(
    plan: &Plan,
    layout: &Layout,
    bank: i64,
    w: &Busy,
    phase: &Phase,
    skip: Option<&Phase>,
) -> Vec<f64> {
    let sizes = &layout.sizes;
    let pass = &plan.passes[w.pass];
    let names = |i: BufferId| {
        let read = |read: &Read| matches!(read.held, Held::Tile(buffer, _) if buffer == i);
        pass.reads.iter().any(read)
            || pass.writes.iter().any(|write| write.into == i)
            || pass.scratch.iter().any(|&(_, buffer)| buffer == i)
    };
    let mut beats = vec![];
    for group in &layout.groups {
        let stride = ceil(group.iter().map(|&i| sizes[i]).sum(), bank) as usize;
        let start = beats.len();
        beats.resize(start + stride * 2, f64::NEG_INFINITY);
        let mut offset = 0;
        for &i in group {
            let mut at = offset;
            offset += sizes[i];
            let total = if skip.is_some_and(|s| s.words[i] > 0.) {
                0.
            } else {
                phase.words[i]
            };
            // The common matrix phase includes streams used only in the
            // finishing round. Without a slot named by this dispatch,
            // their traffic is spread over both slots.
            let split = plan.buffers[i].slots == 2 && !names(i);
            let region = start + (w.slots >> i & 1) as usize * stride;
            while at < offset {
                let bytes = (offset - at).min(bank - at % bank);
                let words = total * (bytes as f64 / sizes[i] as f64);
                let index = (at / bank) as usize;
                let mut add = |bank: usize, words| beats[bank] = beats[bank].max(0.) + words;
                if split {
                    add(start + index, words * 0.5);
                    add(start + stride + index, words * 0.5);
                } else {
                    add(region + index, words);
                }
                at += bytes;
            }
        }
    }
    beats
}

/// Adds the cycles lost on shared banks to the prices of the passes. False
/// when none are.
pub(super) fn charge(
    plan: &Plan,
    layout: &Layout,
    phases: Phases,
    bank: i64,
    windows: &[Busy],
    array: Option<&mut ArrayPrice>,
    prices: &mut [Price],
) -> bool {
    let produces = |pass: PassId| layout.works[pass].product;
    let blocks = array.as_ref().map_or(1., |array| array.blocks);
    // The phases that share banks with other units: of a product its own, not
    // those of the stream behind it.
    let shared = |pass: PassId| {
        let own = phases.of_pass(pass);
        if produces(pass) {
            &own[..1]
        } else {
            own
        }
    };
    let matrix: Vec<_> = windows
        .iter()
        .filter(|w| produces(w.pass) && w.end > w.start)
        .collect();
    let mut lost = vec![[0.; 2]; prices.len()];
    let mut count = vec![[0.; 2]; prices.len()];
    let mut first = 0;
    for w in windows {
        let i = w.pass;
        count[i][0] += 1.;
        let riding = produces(i);
        let (start, end, ph) = if riding {
            let Some([_, _, ride]) = phases.array else {
                continue;
            };
            let Some((s, e)) = w.riding else { continue };
            count[i][1] += 1.;
            (s, e, std::slice::from_ref(ride))
        } else {
            (w.start, w.end, shared(i))
        };
        while first < matrix.len() && matrix[first].end <= start {
            first += 1
        }
        let runs = &prices[i].runs;
        // When so many of its runs are over.
        let at = |count: usize| match count {
            0 => start as f64,
            count if count >= runs.len() => end as f64,
            count => {
                let cycles = |runs: &[i64]| runs.iter().sum::<i64>() as f64;
                start as f64 + cycles(&runs[..count]) / cycles(runs) * (end - start) as f64
            }
        };
        for (index, phase) in ph.iter().enumerate() {
            let low = at(index);
            let high = at(index + 1);
            if high <= low {
                continue;
            }
            for &m in &matrix[first..] {
                if m.start as f64 >= high {
                    break;
                }
                let overlap = high.min(m.end as f64) - low.max(m.start as f64);
                if overlap <= 0. || std::ptr::eq(m, w) {
                    continue;
                }
                let body = &shared(m.pass)[0];
                let a = loads(plan, layout, bank, w, phase, None);
                let b = loads(plan, layout, bank, m, body, riding.then_some(phase));
                let rate = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| x / (high - low) + y * blocks / (m.end - m.start) as f64)
                    .fold(1., f64::max);
                let delay = (rate - 1.) * overlap;
                lost[i][riding as usize] += delay;
                lost[m.pass][0] += delay;
            }
        }
    }
    if lost.iter().all(|v| *v == [0., 0.]) {
        return false;
    }
    for &i in &plan.order {
        if (array.is_none() || !produces(i)) && lost[i][0] > 0. {
            let lost = (lost[i][0] / count[i][0]).ceil() as i64;
            prices[i].span += lost;
            if let Some(last) = prices[i].runs.last_mut() {
                *last += lost;
            }
        }
    }
    let Some(array) = array else { return true };
    let mean = |part: usize| {
        let mut sum = 0.;
        let mut n = 0.;
        for &i in plan.order.iter().filter(|&&i| produces(i)) {
            if lost[i][part] > 0. {
                sum += lost[i][part];
                n += count[i][part];
            }
        }
        if n > 0. {
            sum / n
        } else {
            0.
        }
    };
    array.steady += mean(0);
    array.riding = array.riding.map(|r| r + mean(1));
    for &i in plan.order.iter().filter(|&&i| produces(i)) {
        prices[i].span = array.steady.ceil() as i64;
        if let Some(r) = array.riding {
            let launch = i64::from(plan.passes[i].units.vector) * VECTOR_LAUNCH_CYCLES;
            prices[i].riding = r.ceil() as i64 + launch;
        }
    }
    true
}
