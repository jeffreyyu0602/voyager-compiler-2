//! Step 2: which ops the copies between DRAM and a tile do on the way.
//!
//! A copy can slice, step, pad, permute, repeat and regroup. A chain of such
//! ops behind an input is one copy ([`Combined`]) or is refused.
use super::rewrites::{Draft, Piece};
use super::units::tuple;
use super::Way;
use crate::plan::{Dim, Dims, Few, Moves, Order, Pad, Plan, Refusal, Start, Tile, Window};
use crate::program::{OpId, OpKind, Pool, Program, ValueId};

/// Elements of one dim of a source: `length` of them, `step` apart. A step of
/// 0 repeats one element.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Part {
    pub dim: usize,
    pub length: i64,
    pub step: i64,
}
impl Part {
    /// This part directly outside `inner`, as one part.
    fn joined(self, inner: Self) -> Option<Self> {
        let one = self.dim == inner.dim && self.step == inner.step * inner.length;
        one.then_some(Self {
            length: self.length * inner.length,
            ..inner
        })
    }
}

/// What each dim of a value is made of, outermost first; nothing for a dim of
/// one element.
pub type Parts = Vec<Vec<Part>>;

pub fn parts_of(shape: &[i64]) -> Parts {
    let part = |(dim, &length): (usize, &i64)| {
        let one = Part {
            dim,
            length,
            step: 1,
        };
        Vec::from_iter((length > 1).then_some(one))
    };
    shape.iter().enumerate().map(part).collect()
}

/// The parts of a view's dims. None when a dim ends inside a part that it
/// does not cut evenly.
pub fn regroup(parts: &Parts, shape: &[i64]) -> Option<Parts> {
    let mut rest: Vec<Part> = parts.iter().flatten().copied().collect();
    let mut dims = vec![];
    for &size in shape.iter().rev() {
        let mut needed = size;
        let mut dim: Vec<Part> = vec![];
        while needed > 1 {
            let part = rest.pop()?;
            let taken = if needed % part.length == 0 {
                part
            } else if part.length % needed == 0 {
                rest.push(Part {
                    length: part.length / needed,
                    step: part.step * needed,
                    ..part
                });
                Part {
                    length: needed,
                    ..part
                }
            } else {
                return None;
            };
            needed /= taken.length;
            match dim.last().and_then(|&inner| taken.joined(inner)) {
                Some(joined) => *dim.last_mut()? = joined,
                None => dim.push(taken),
            }
        }
        dim.reverse();
        dims.push(dim);
    }
    dims.reverse();
    Some(dims)
}

/// What an op that computes nothing does. Zero pads and slices of everything
/// are moves here and views too.
impl Program {
    pub fn shape(&self, value: ValueId) -> &[i64] {
        &self.values[value].shape
    }
    /// The operand an op works on, which its first argument names.
    pub fn source(&self, op: OpId) -> Option<ValueId> {
        self[op].operands().next()
    }
    fn resized(&self, op: OpId) -> bool {
        let shape = |v| self.shape(v);
        self.source(op).map(shape) != self[op].results.first().map(|&v| shape(v))
    }
    pub fn moves_data(&self, op: OpId) -> bool {
        match &self[op].kind {
            OpKind::Slice { .. } | OpKind::Pad { .. } => true,
            OpKind::Permute { order } => self
                .source(op)
                .is_some_and(|source| reorders(order, self.shape(source))),
            _ => false,
        }
    }
    pub fn is_view(&self, op: OpId) -> bool {
        match &self[op].kind {
            OpKind::View => true,
            OpKind::Clone { contiguous } => *contiguous,
            OpKind::Permute { .. } => !self.moves_data(op),
            OpKind::Select { dim } => self
                .source(op)
                .is_some_and(|source| self.shape(source)[*dim] == 1),
            OpKind::Slice { .. } | OpKind::Expand => !self.resized(op),
            OpKind::Pad { before, after, .. } => before.iter().chain(after).all(|&n| n == 0),
            OpKind::Cast => self.source(op).is_some_and(|source| {
                let result = &self.values[self[op].results[0]];
                self.values[source].computed_as == result.computed_as
            }),
            _ => false,
        }
    }
    pub fn is_broadcast(&self, op: OpId) -> bool {
        matches!(self[op].kind, OpKind::Expand | OpKind::Repeat) && !self.is_view(op)
    }
    /// The dims a reduction reduces, and whether it keeps them with one
    /// element. An average pool to one element is one too, but for the pool
    /// that opens a kernel.
    pub fn reduces(&self, op: OpId) -> Option<(Vec<usize>, bool)> {
        match &self[op].kind {
            OpKind::Reduce { dims, keep, .. } => Some((dims.clone(), *keep)),
            OpKind::Pool(pool) if pool.adaptive && !pool.max && self.order.first() != Some(&op) => {
                let rows = if pool.channels_last { 1 } else { 2 };
                let shape = self.shape(self[op].results[0]);
                let one = shape[rows..rows + 2] == [1, 1];
                one.then(|| (vec![rows, rows + 1], true))
            }
            _ => None,
        }
    }
    fn is_permute(&self, op: OpId) -> bool {
        matches!(self[op].kind, OpKind::Permute { .. })
    }
    /// A view that only adds or drops dims of one element.
    pub fn is_unit_view(&self, op: OpId) -> bool {
        let long = |v| self.shape(v).iter().filter(|&&n| n > 1);
        self.is_view(op)
            && self
                .source(op)
                .is_some_and(|source| long(source).eq(long(self[op].results[0])))
    }
}

/// Whether a permute changes the order of the dims longer than one.
pub fn reorders(order: &[usize], shape: &[i64]) -> bool {
    let long = order.iter().filter(|&&dim| shape[dim] > 1);
    !long.is_sorted()
}

/// One step of a chain: an op, or the ops that repeat each element of a dim.
#[derive(Clone, Debug)]
pub struct Step {
    pub ops: Vec<OpId>,
    pub last: OpId,
    /// The dim whose elements it repeats, and how often.
    repeat: Option<(usize, i64)>,
}
impl Step {
    fn one(op: OpId) -> Self {
        Self {
            ops: vec![op],
            last: op,
            repeat: None,
        }
    }
}

/// An input its load moves.
#[derive(Clone, Debug)]
pub struct Load {
    pub input: ValueId,
    /// The value the kernel reads in its place.
    pub value: ValueId,
    /// The ops the load does.
    pub ops: Vec<OpId>,
    /// Those of them that are views behind the last move of their run.
    pub views: Vec<OpId>,
    pub moves: Combined,
}

/// Several moves as one copy: it views the input, takes a window of it,
/// permutes, repeats, pads, and names the result regrouped.
#[derive(Clone, Debug, Default)]
pub struct Combined {
    /// The input with the dims cut that a view splits, when one does.
    pub seen_as: Option<Dims>,
    /// Per dim of the input as seen: start, count and step.
    pub window: Option<Few<(i64, i64, i64)>>,
    pub order: Order,
    pub repeat: Dims,
    pub pad: Option<Pad>,
    /// The landed dims each dim of the value is made of, when it is another
    /// shape.
    pub pieces: Option<Parts>,
}

impl Draft {
    /// The chain of moves that starts at `first`, each read by the next alone.
    pub fn chain(&self, first: OpId) -> Vec<Step> {
        let mut chain = vec![];
        let mut next = Some(first);
        while let Some(op) = next {
            if self.program.moves_data(op) || self.program.is_permute(op) {
                chain.push(Step::one(op));
            } else if let Some(run) = self.repeat_run(op) {
                chain.push(run);
            } else {
                // Views stand between two moves, not in front of the first.
                let views = self.follow(op, |view| self.program.is_unit_view(view));
                let last = views.last().filter(|_| !chain.is_empty());
                let Some(behind) = last.and_then(|&view| self.only_reader(view)) else {
                    break;
                };
                if !self.program.moves_data(behind) && self.repeat_run(behind).is_none() {
                    break;
                }
                chain.extend(views.into_iter().map(Step::one));
                next = Some(behind);
                continue;
            }
            next = chain.last().and_then(|step| self.only_reader(step.last));
        }
        chain
    }

    /// The op that alone reads what `op` makes, as its first operand. A result
    /// of the kernel is read by its caller too.
    pub fn only_reader(&self, op: OpId) -> Option<OpId> {
        let &[value] = self.program[op].results.as_slice() else {
            return None;
        };
        let mut readers = self.program.readers(value);
        let reader = readers.next()?;
        let first = self.program.source(reader) == Some(value);
        let once = self.program[reader].operands().filter(|&v| v == value);
        let alone = readers.next().is_none() && once.count() == 1 && !self.returns(value);
        (first && alone).then_some(reader)
    }

    /// `op` and the ops behind it, each read by the next alone, while they
    /// `belong`.
    fn follow(&self, op: OpId, belong: impl Fn(OpId) -> bool) -> Vec<OpId> {
        let next = |&op: &OpId| self.only_reader(op).filter(|&op| belong(op));
        std::iter::successors(Some(op).filter(|&op| belong(op)), next).collect()
    }

    /// The inputs whose loads move them, in the order of the inputs.
    pub fn loads(&mut self) -> Result<Vec<Load>, Refusal> {
        let mut loads = vec![];
        let mut at = 0;
        // A chain read by several moves adds inputs behind the last one.
        while let Some(&input) = self.program.inputs.get(at) {
            at += 1;
            if self.is_whole(input) {
                continue;
            }
            let readers: Vec<_> = self.program.readers(input).collect();
            for first in readers {
                if self.program.source(first) == Some(input) {
                    loads.extend(self.load(input, first)?);
                }
            }
        }
        Ok(loads)
    }
    /// The readers of what an op makes, when there are several and all move
    /// it: the first, then those the kernel came with before those made here,
    /// which is how their loads are numbered.
    fn moves_of(&self, op: OpId) -> Option<Vec<OpId>> {
        let program = &self.program;
        let value = program[op].results[0];
        let mut readers: Vec<_> = program.readers(value).collect();
        let moved = |&op: &OpId| {
            program.source(op) == Some(value) && (program.moves_data(op) || program.is_permute(op))
        };
        let all = readers.len() > 1 && !self.returns(value) && readers.iter().all(moved);
        if !all {
            return None;
        }
        readers[1..].sort_by_key(|&op| self.is_new(op));
        Some(readers)
    }

    /// What the load of `input` takes of the ops from `first` on, if it moves.
    fn load(&mut self, input: ValueId, first: OpId) -> Result<Option<Load>, Refusal> {
        let mut chain = self.chain(first);
        let Some(mut last) = chain.last().map(|step| step.last) else {
            return Ok(None);
        };
        // A moved value that several moves read is loaded once for each.
        while let Some(readers) = self.moves_of(last) {
            for &reader in &readers[1..] {
                self.read_again(self.program[last].results[0], reader)?;
            }
            chain = self.chain(first);
            last = chain.last().map_or(last, |step| step.last);
        }
        let repeats = |&op: &OpId| self.program[op].kind == OpKind::Repeat;
        let moves = chain.iter().any(|step| match step.repeat {
            Some(_) => step.ops.iter().any(repeats) || !self.program.is_broadcast(step.last),
            None => self.program.moves_data(step.last),
        });
        if !moves || self.returned(last) {
            return Ok(None);
        }
        let sliced = |step: &Step| matches!(self.program[step.last].kind, OpKind::Slice { .. });
        if chain.iter().all(sliced) && self.read_unmoved(input, first) {
            return Ok(None);
        }
        let mut views = self.views_behind(last);
        chain.extend(views.iter().copied().map(Step::one));
        let second = views.last().and_then(|&view| self.only_reader(view));
        let second = second.filter(|&op| self.program.is_permute(op));
        if let Some(op) = second.filter(|&op| self.program.moves_data(op) && !self.returned(op)) {
            chain.push(Step::one(op));
            let behind = self.views_behind(op);
            chain.extend(behind.iter().copied().map(Step::one));
            views.extend(behind);
        }
        let last = chain.last().map_or(last, |step| step.last);
        Ok(Some(Load {
            input,
            value: self.program[last].results[0],
            views,
            moves: self.compose(input, &chain)?,
            ops: chain.into_iter().flat_map(|step| step.ops).collect(),
        }))
    }

    /// The views behind an op, each read by the next alone, none a result.
    fn views_behind(&self, op: OpId) -> Vec<OpId> {
        let unreturned = |view| self.program.is_view(view) && !self.returned(view);
        self.only_reader(op)
            .map_or(vec![], |first| self.follow(first, unreturned))
    }

    /// Whether another op reads the input, under any of its reads, otherwise
    /// than through a move.
    fn read_unmoved(&self, input: ValueId, first: OpId) -> bool {
        let again = |&&other: &&ValueId| self.first_read(other) == self.first_read(input);
        let reads = self.program.inputs.iter().filter(again);
        reads
            .flat_map(|&input| self.program.readers(input))
            .any(|op| op != first && !self.program.moves_data(op))
    }

    fn compose(&self, input: ValueId, chain: &[Step]) -> Result<Combined, Refusal> {
        let program = &self.program;
        let mut composer = Composer::new(program.shape(input));
        let name = |op: OpId| &program.values[program[op].results[0]].name;
        let refuse = |op: OpId, why: &str| {
            Refusal::unbuilt(format!(
                "{} on kernel input {}: {why}; a load doing it is not built",
                name(op),
                program.values[input].name,
            ))
        };
        for step in chain {
            let shape = program.shape(program[step.last].results[0]);
            let done = match (step.repeat, &program[step.last].kind) {
                (Some((dim, times)), _) => composer.repeat(dim, times),
                (None, OpKind::Permute { order }) => {
                    composer.permute(order);
                    Ok(())
                }
                (None, &OpKind::Slice { dim, start, step }) => {
                    composer.slice(dim, start, step, shape[dim])
                }
                (
                    None,
                    OpKind::Pad {
                        before,
                        after,
                        fill,
                    },
                ) => composer.pad(before, after, *fill),
                _ => {
                    composer.view(shape);
                    Ok(())
                }
            };
            done.map_err(|why| refuse(step.ops[0], &why))?;
        }
        let steps = composer.dims.iter().any(|dim| dim.step > 1);
        let last = chain.last().filter(|_| steps && composer.fill.is_some());
        if let Some(step) = last {
            return Err(refuse(step.last, "a pad and a step in one load"));
        }
        composer.finish()
    }

    /// The longest run of views and broadcasts from `op` on that repeats each
    /// element of one dim and changes nothing else.
    fn repeat_run(&self, op: OpId) -> Option<Step> {
        let program = &self.program;
        let source = program.shape(program.source(op)?);
        let ops = self.follow(op, |op| program.is_view(op) || program.is_broadcast(op));
        let whole = parts_of(source);
        let mut parts = whole.clone();
        let mut longest = None;
        for (i, &op) in ops.iter().enumerate() {
            let shape = program.shape(program[op].results[0]);
            parts = spread(program, op, &parts)?;
            if shape.len() != source.len() {
                continue;
            }
            let mut changed = (0..source.len()).filter(|&dim| parts[dim] != whole[dim]);
            let (Some(dim), None) = (changed.next(), changed.next()) else {
                continue;
            };
            let repeated = parts[dim].split_last();
            if repeated.is_some_and(|(last, rest)| last.step == 0 && *rest == whole[dim]) {
                longest = Some(Step {
                    ops: ops[..=i].to_vec(),
                    last: op,
                    repeat: Some((dim, shape[dim] / source[dim].max(1))),
                });
            }
        }
        longest
    }
}

/// The parts of what a view, permute or broadcast makes of a value.
pub fn spread(program: &Program, op: OpId, parts: &Parts) -> Option<Parts> {
    let source = program.shape(program.source(op)?);
    let shape = program.shape(program[op].results[0]);
    Some(match &program[op].kind {
        OpKind::Permute { order } => order.iter().map(|&dim| parts[dim].clone()).collect(),
        OpKind::Expand | OpKind::Repeat => stretched(source, shape, parts)?,
        _ => regroup(parts, shape)?,
    })
}

/// The parts of a value that repeats one of shape `source`, lined up from the
/// last dim.
pub fn stretched(source: &[i64], shape: &[i64], parts: &Parts) -> Option<Parts> {
    let added = shape.len().checked_sub(source.len())?;
    let dims = shape.iter().enumerate().map(|(dim, &length)| {
        let old = dim.checked_sub(added);
        let times = length / old.map_or(1, |old| source[old].max(1));
        let copies = (times > 1).then_some(Part {
            dim: usize::MAX,
            length: times,
            step: 0,
        });
        let inner = old.map_or(&[][..], |old| &parts[old]);
        copies.into_iter().chain(inner.iter().copied()).collect()
    });
    Some(dims.collect())
}

/// A dim of the input as the copy sees it, and what the chain did to it.
#[derive(Clone, Copy, Debug)]
struct Landing {
    length: i64,
    start: i64,
    step: i64,
    count: i64,
    before: i64,
    repeat: i64,
    /// Its length with fill and repeats.
    landed: i64,
    padded: bool,
    /// A view merged or split it, so only all of it can land.
    whole: bool,
}
impl Landing {
    fn all(length: i64) -> Self {
        Self {
            length,
            start: 0,
            step: 1,
            count: length,
            before: 0,
            repeat: 1,
            landed: length,
            padded: false,
            whole: false,
        }
    }
}

/// A chain while it is put together, op by op.
struct Composer {
    /// The dims of the input; the ones a view split stand behind.
    dims: Vec<Landing>,
    /// Their order in the input.
    order: Vec<usize>,
    /// The dims each dim of the value so far holds.
    parts: Parts,
    /// Dims of one element that a view dropped.
    dropped: Vec<usize>,
    fill: Option<f64>,
    /// A view split a dim of the input that the copy reads as two.
    cut: bool,
}

type Why = Result<(), String>;

impl Composer {
    fn new(shape: &[i64]) -> Self {
        let whole = |(dim, &length)| {
            vec![Part {
                dim,
                length,
                step: 1,
            }]
        };
        Self {
            dims: shape.iter().map(|&length| Landing::all(length)).collect(),
            order: (0..shape.len()).collect(),
            parts: shape.iter().enumerate().map(whole).collect(),
            dropped: vec![],
            fill: None,
            cut: false,
        }
    }

    /// Dim `dim` of the value, when it is one whole dim of the input.
    fn one(&mut self, dim: usize) -> Result<&mut Landing, String> {
        let split = || "a move of a dim a view added, merged or split".to_owned();
        let &[part] = self.parts[dim].as_slice() else {
            return Err(split());
        };
        let landing = &mut self.dims[part.dim];
        let one = part.step == 1 && part.length == landing.landed && !landing.whole;
        one.then_some(landing).ok_or_else(split)
    }

    /// Notes that a dim of the value has another length now.
    fn relength(&mut self, dim: usize) {
        for part in &mut self.parts[dim] {
            part.length = self.dims[part.dim].landed;
        }
    }

    fn permute(&mut self, order: &[usize]) {
        self.parts = order.iter().map(|&dim| self.parts[dim].clone()).collect();
    }

    fn repeat(&mut self, dim: usize, times: i64) -> Why {
        let landing = self.one(dim)?;
        if landing.padded {
            return Err("a repeat of a padded dim".into());
        }
        landing.repeat *= times;
        landing.landed *= times;
        self.relength(dim);
        Ok(())
    }

    fn slice(&mut self, dim: usize, start: i64, step: i64, count: i64) -> Why {
        let landing = self.one(dim)?;
        if landing.padded {
            return Err("a slice of a padded dim".into());
        }
        if landing.repeat > 1 {
            return Err("a slice of a repeated dim".into());
        }
        landing.start += start * landing.step;
        landing.step *= step;
        landing.count = count;
        landing.landed = count;
        self.relength(dim);
        Ok(())
    }

    fn pad(&mut self, before: &[i64], after: &[i64], fill: f64) -> Why {
        if before.iter().chain(after).any(|&n| n > 0) {
            match self.fill {
                Some(old) if old != fill => {
                    return Err(format!("a fill of {fill:?} over one of {old:?}"));
                }
                _ => self.fill = Some(fill),
            }
        }
        for dim in (0..before.len()).rev() {
            let (before, after) = (before[dim], after[dim]);
            if (before, after) == (0, 0) {
                continue;
            }
            let landing = self.one(dim)?;
            if before.min(after) < 0 {
                if landing.padded {
                    return Err("a crop of a padded dim".into());
                }
                if landing.repeat > 1 {
                    return Err("a crop of a repeated dim".into());
                }
                landing.start -= before.min(0) * landing.step;
                landing.count += before.min(0) + after.min(0);
            }
            if before.max(after) > 0 {
                if landing.repeat > 1 {
                    if landing.length > 1 {
                        return Err("a pad of a repeated dim".into());
                    }
                    landing.count = std::mem::replace(&mut landing.repeat, 1);
                    landing.step = 0;
                } else if landing.count != landing.length {
                    return Err("a pad of a dim a slice cut".into());
                }
                landing.before += before.max(0);
                landing.padded = true;
            }
            landing.landed += before + after;
            self.relength(dim);
        }
        Ok(())
    }

    fn view(&mut self, shape: &[i64]) {
        let held = std::mem::take(&mut self.parts);
        let mut rest: Vec<Part> = vec![];
        for part in held.into_iter().flatten() {
            if self.dims[part.dim].landed > 1 {
                rest.push(part);
            } else {
                self.dropped.push(part.dim);
            }
        }
        // From the outermost dim in: a dim that ends inside a part cuts the
        // input there.
        rest.reverse();
        let mut dims: Parts = vec![vec![]; shape.len()];
        let mut at = 0;
        while at < shape.len() {
            let first = at;
            let mut needed = shape[at];
            at += 1;
            let mut dim: Vec<Part> = vec![];
            while needed > 1 {
                let Some(part) = rest.pop() else { return };
                if needed % part.length == 0 {
                    needed /= part.length;
                    dim.push(part);
                    continue;
                }
                if part.length % needed == 0 {
                    let (outer, inner) = self.split(part, part.length / needed);
                    rest.push(inner);
                    dim.push(outer);
                    break;
                }
                // Dims and parts end together only further in: the parts up to
                // there land whole, all under this dim.
                let mut held = part.length;
                dim.push(part);
                while needed != held {
                    if needed < held {
                        needed *= shape[at];
                        at += 1;
                    } else {
                        let Some(part) = rest.pop() else { return };
                        held *= part.length;
                        dim.push(part);
                    }
                }
                for part in &mut dim {
                    self.dims[part.dim].whole = true;
                    part.step = 0;
                }
                break;
            }
            for part in dim {
                let outer = dims[first].last_mut();
                match outer.and_then(|outer| Some((outer.joined(part)?, outer))) {
                    Some((joined, outer)) => *outer = joined,
                    None => dims[first].push(part),
                }
            }
        }
        self.parts = dims;
    }

    /// Cuts a part `inner` elements from its end: the dim of the input too,
    /// when the copy can read it as two.
    fn split(&mut self, part: Part, inner: i64) -> (Part, Part) {
        let outer = part.length / inner;
        let dim = self.dims[part.dim];
        let plain = dim.step == 1 && !dim.padded && dim.repeat == 1 && !dim.whole;
        if plain && dim.start % inner == 0 && dim.length % inner == 0 {
            self.dims[part.dim] = Landing {
                start: dim.start / inner,
                ..Landing::all(dim.length / inner)
            };
            self.dims[part.dim].count = outer;
            self.dims[part.dim].landed = outer;
            self.dims.push(Landing::all(inner));
            self.cut = true;
            let added = self.dims.len() - 1;
            let place = self.order.iter().position(|&dim| dim == part.dim);
            self.order.insert(place.map_or(0, |place| place + 1), added);
            let cut = |dim, length| Part {
                dim,
                length,
                step: 1,
            };
            return (cut(part.dim, outer), cut(added, inner));
        }
        self.dims[part.dim].whole = true;
        let outside = Part {
            length: outer,
            step: part.step * inner,
            ..part
        };
        let inside = Part {
            length: inner,
            ..part
        };
        (outside, inside)
    }

    fn finish(self) -> Result<Combined, Refusal> {
        let mut landed: Vec<usize> = vec![];
        for dim in self.parts.iter().flatten().map(|part| part.dim) {
            if !landed.contains(&dim) {
                landed.push(dim);
            }
        }
        landed.extend(&self.dropped);
        let seen = |id: usize| self.order.iter().position(|&dim| dim == id);
        let place = |id: usize| landed.iter().position(|&dim| dim == id);
        let input = || self.order.iter().map(|&dim| self.dims[dim]);
        let lands = || landed.iter().map(|&dim| self.dims[dim]);
        let windowed = |dim: Landing| (dim.start, dim.count, dim.step) != (0, dim.length, 1);
        let straight = self.parts.len() == landed.len()
            && (self.parts.iter().zip(&landed)).all(|(parts, &dim)| match parts.as_slice() {
                [part] => part.dim == dim && part.step == 1 && !self.dims[dim].whole,
                _ => false,
            });
        let pieces = self.parts.iter().map(|dim| {
            let piece = |part: &Part| {
                Some(Part {
                    dim: place(part.dim)?,
                    ..*part
                })
            };
            dim.iter().filter_map(piece).collect()
        });
        let window = input()
            .any(windowed)
            .then(|| Few::collect(input().map(|dim| (dim.start, dim.count, dim.step))));
        Ok(Combined {
            seen_as: match self.cut {
                true => Some(Dims::collect(input().map(|dim| dim.length))?),
                false => None,
            },
            window: window.transpose()?,
            order: Order::collect(landed.iter().filter_map(|&dim| seen(dim)))?,
            repeat: Dims::collect(lands().map(|dim| dim.repeat))?,
            pad: match self.fill {
                Some(fill) => Some(Pad {
                    before: Dims::collect(lands().map(|dim| dim.before))?,
                    bounds: Dims::collect(lands().map(|dim| dim.count))?,
                    fill,
                }),
                None => None,
            },
            pieces: (!straight).then(|| pieces.collect()),
        })
    }
}

/// The dims of a tile that a load lands, as the load counts them.
struct Lands<'a> {
    way: &'a Way,
    load: &'a Load,
    /// The tile of the value.
    tile: &'a Tile,
    plan: &'a Plan,
}

impl Pool {
    /// The dims of its rows and columns.
    pub fn slides(&self) -> [usize; 2] {
        match self.channels_last {
            true => [1, 2],
            false => [2, 3],
        }
    }
}

impl Way {
    /// Gives the operand of the pool that opens the kernel the rows and columns
    /// that the windows of the result's tile read.
    pub fn widen_pool_tile(&self, pool: &Pool, tiles: &mut [Result<Tile, Refusal>]) {
        let program = &self.draft.program;
        let op = program.order[0];
        let result = &tiles[program[op].results[0]];
        let (Ok(result), Some(source)) = (result.clone(), program.source(op)) else {
            return;
        };
        let window = &pool.window;
        let mut tile = result;
        for (i, dim) in pool.slides().into_iter().enumerate() {
            let taps = window.dilation[i] * (window.size[i] - 1) + 1;
            tile[dim].size = (tile[dim].size - 1) * window.stride[i] + taps;
        }
        tiles[source] = Ok(tile);
    }

    /// Whether this op is the pool that opens the kernel.
    pub fn opens(&self, op: OpId) -> bool {
        self.pool.is_some() && self.draft.program.order[0] == op
    }

    /// The copy of a pool's tile, which steps by the windows of one tile and
    /// starts in the pool's padding.
    pub fn pool_copy(
        &self,
        pool: &Pool,
        value: ValueId,
        tile: &Tile,
    ) -> Result<(Moves, Tile), Refusal> {
        let window = &pool.window;
        let mut pitch: Dims = Few::collect(tile.iter().map(|dim| dim.size))?;
        let mut before: Dims = Few::collect(tile.iter().map(|_| 0))?;
        for (i, dim) in pool.slides().into_iter().enumerate() {
            let taps = window.dilation[i] * (window.size[i] - 1) + 1;
            pitch[dim] += window.stride[i] - taps;
            before[dim] = window.padding[i];
        }
        let shape = self.draft.program.shape(value);
        let moves = Moves {
            pitch: Some(pitch),
            pad: Some(Pad {
                before,
                bounds: Few::collect(shape.iter().copied())?,
                fill: if pool.max { f64::NEG_INFINITY } else { 0. },
            }),
            ..Moves::default()
        };
        Ok((moves, *tile))
    }

    /// The copy of one tile of an input that no load moves, and the tile as it
    /// follows the loops.
    pub fn plain_copy(&self, input: ValueId, tile: &Tile) -> Result<(Moves, Tile), Refusal> {
        let shape = self.draft.program.shape(input);
        let mut tile = *tile;
        for (d, &length) in tile.iter_mut().zip(shape) {
            d.stretched = length == 1;
        }
        let mut moves = Moves::default();
        if let Some(piece) = self.draft.piece(input) {
            let count = Few::collect(shape.iter().copied())?;
            moves.window = Some(Window::along(piece.dim, piece.start, &count));
        }
        Ok((moves, tile))
    }
}

impl Load {
    /// The length of a dim as the copy lands it, repeats and padding included.
    fn landed_length(&self, program: &Program, dim: usize) -> i64 {
        match &self.moves.pieces {
            Some(pieces) => {
                let parts = pieces.iter().flatten().filter(|part| part.dim == dim);
                parts.map(|part| part.length).product()
            }
            None => program.shape(self.value)[dim],
        }
    }
    /// Whether a tile holds a part of a dim that the copy pads.
    pub fn cuts_padding(&self, program: &Program, tile: &Tile) -> bool {
        let Some(pad) = &self.moves.pad else {
            return false;
        };
        let padded = |dim: usize| {
            pad.bounds[dim] * self.moves.repeat[dim] != self.landed_length(program, dim)
        };
        let shape = program.shape(self.value).iter().enumerate();
        let mut cut = shape.filter(|&(dim, &length)| tile[dim].size < length);
        match &self.moves.pieces {
            Some(pieces) => cut.any(|(dim, _)| pieces[dim].iter().any(|part| padded(part.dim))),
            None => cut.any(|(dim, _)| padded(dim)),
        }
    }
    /// The copy that lands one tile of its value, and that tile.
    pub fn copy(&self, way: &Way, tile: &Tile, plan: &Plan) -> Result<(Moves, Tile), Refusal> {
        let lands = Lands {
            way,
            load: self,
            tile,
            plan,
        };
        let shape = way.draft.program.shape(self.value);
        let combined = &self.moves;
        let mut moves = Moves {
            seen_as: combined.seen_as,
            window: match &combined.window {
                Some(window) => Some(Window {
                    start: Few::collect(window.iter().map(|w| Start {
                        at: w.0,
                        moves: None,
                    }))?,
                    count: Few::collect(window.iter().map(|w| w.1))?,
                    step: Few::collect(window.iter().map(|w| w.2))?,
                }),
                None => None,
            },
            pad: combined.pad,
            ..Moves::default()
        };
        let mut order = combined.order;
        let mut landed = *tile;
        let mut places = None;
        if let Some(pieces) = &combined.pieces {
            let (dims, laid) = lands.regrouped(pieces)?;
            (landed, places) = (dims, Some(laid));
        }
        lands.repeat(&mut moves, &mut landed)?;
        if let Some(places) = places {
            // What the tile holds several elements of lies as in the value.
            let from = |list: &Dims| Few::collect(places.iter().map(|&p| list[p]));
            landed = Few::collect(places.iter().map(|&p| landed[p]))?;
            order = Few::collect(places.iter().map(|&p| order[p]))?;
            if let Some(pad) = &mut moves.pad {
                (pad.before, pad.bounds) = (from(&pad.before)?, from(&pad.bounds)?);
            }
        }
        moves.order = (!order.iter().is_sorted()).then_some(order);
        if let Some(piece) = way.draft.piece(self.input) {
            moves.shift(piece, &way.draft)?;
        }
        let mut tile = *tile;
        for (d, &length) in tile.iter_mut().zip(shape) {
            d.stretched = length == 1;
        }
        if combined.pieces.is_none() {
            for (dim, d) in landed.iter_mut().enumerate() {
                d.stretched = tile[dim].stretched;
            }
            return Ok((moves, landed));
        }
        for d in tile.iter_mut() {
            (d.hold, d.wrap) = (1, None);
        }
        moves.landed = Some(landed);
        Ok((moves, tile))
    }
}

impl Lands<'_> {
    /// The part of each landed dim that one step holds, and the order the copy
    /// lands them in: of the dims the tile holds several elements of, that of
    /// the value.
    fn regrouped(&self, pieces: &Parts) -> Result<(Tile, Order), Refusal> {
        const NO_BOX: &str = "on a tile of {}, {} holds parts of a landed dim that are no box of it or step by digits; one load landing that is not built";
        let program = &self.way.draft.program;
        let shape = program.shape(self.load.value);
        let count = self.load.moves.order.len();
        // The dims of one element that a view dropped stay as they are here.
        let dropped = Dim {
            stretched: true,
            ..Dim::whole(1)
        };
        let mut landed: Tile = Few::collect((0..count).map(|_| dropped))?;
        let mut long: Order = Few::default();
        // The landed dims of the parts it steps through one by one.
        let mut single: Order = Few::default();
        // How far apart the elements of the part before lie in the landed dim.
        let mut outer = 0;
        let shared = |dim| pieces.iter().flatten().filter(|p| p.dim == dim).count() > 1;
        for (dim, parts) in pieces.iter().enumerate() {
            let cut = self.tile[dim].size < shape[dim];
            if cut && (parts.is_empty() || parts.iter().any(|part| part.step == 0)) {
                return Err(self.refuse(
                    "a tile {} of {} cuts a dim of a view whose dims end no part of the dims the load lands; one load landing it is not built",
                ));
            }
            for (place, part) in parts.iter().enumerate() {
                let inner = parts[place + 1..].iter().map(|part| part.length).product();
                let held = match parts.len() {
                    1 => self.tile[dim],
                    _ if part.step == 0 => Dim::whole(part.length),
                    _ => {
                        let at = (self.load.value, dim);
                        let space = &self.way.space;
                        space.digit(program, at, inner, part.length, self.plan)?
                    }
                };
                let all = &mut landed[part.dim];
                if held.size > 1 {
                    let goes_on = long.last() == Some(&part.dim) && part.step < outer;
                    if !goes_on && long.contains(&part.dim) {
                        return Err(self.refuse(
                            "on a tile of {}, {} holds parts of one landed dim apart; one load landing that is not built",
                        ));
                    }
                    if !goes_on {
                        long.push(part.dim)?;
                    }
                    outer = part.step;
                }
                if !shared(part.dim) {
                    *all = held;
                    all.stretched = part.length == 1;
                    continue;
                }
                all.stretched = false;
                if held.size == 1 && part.length > 1 {
                    single.push(part.dim)?;
                }
                // Outermost first: single elements, one part that is cut, then
                // whole parts.
                let whole = held.size == part.length;
                if held.hold != 1 || held.wrap.is_some() || all.size > 1 && !whole {
                    return Err(self.refuse(NO_BOX));
                }
                // The parts inside the first long one are whole in every tile.
                if all.size == 1 {
                    all.loops = all.loops.with(held.loops);
                }
                all.size *= held.size;
            }
        }
        if (0..count)
            .any(|dim| landed[dim].size == 1 && single.iter().filter(|&&of| of == dim).count() > 1)
        {
            return Err(self.refuse(NO_BOX));
        }
        let mut long = long.iter().copied();
        let place = |(place, dim): (usize, &Dim)| match dim.size {
            1 => place,
            _ => long.next().unwrap_or(place),
        };
        let places = Few::collect(landed.iter().enumerate().map(place))?;
        Ok((landed, places))
    }

    /// A refusal that names the tile and the value.
    fn refuse(&self, text: &str) -> Refusal {
        let sizes: Vec<i64> = self.tile.iter().map(|dim| dim.size).collect();
        let name = &self.way.draft.program.values[self.load.value].name;
        let text = text.replacen("{}", &tuple(&sizes), 1);
        Refusal::unbuilt(text.replacen("{}", name, 1))
    }

    /// Lets the loops step several tiles over each element of a repeated dim,
    /// or the copy read a single element again and again.
    fn repeat(&self, moves: &mut Moves, landed: &mut Tile) -> Result<(), Refusal> {
        let program = &self.way.draft.program;
        let name = &program.values[self.load.value].name;
        let Combined { order, repeat, .. } = &self.load.moves;
        let steps = |dim: &Dim| dim.hold != 1 || dim.wrap.is_some();
        let digits = landed.iter().any(steps);
        let both = || {
            Refusal::unbuilt(format!(
                "a tile of {name} cuts a dim a view split, on a load that also repeats a dim or pads that dim; one load doing both is not built"
            ))
        };
        let input = program.shape(self.load.input).iter().copied();
        let seen = moves.seen_as.map_or_else(|| Few::collect(input), Ok)?;
        for (dim, &times) in repeat.iter().enumerate() {
            let length = self.load.landed_length(program, dim);
            let padded = moves.pad.is_some_and(|pad| pad.bounds[dim] != length);
            if padded && steps(&landed[dim]) {
                return Err(both());
            }
            if times == 1 {
                continue;
            }
            if landed[dim].size == 1 && !digits {
                landed[dim].hold *= times;
            } else if seen[order[dim]] == 1 && moves.pad.is_none() {
                let window = moves.window.get_or_insert(Window::along(0, 0, &seen));
                (window.count[order[dim]], window.step[order[dim]]) = (times, 0);
            } else if digits {
                return Err(both());
            } else {
                return Err(Refusal::unbuilt(format!(
                    "a tile of {} along a dim {name} repeats {times} times holds several repeats of one element of a dim longer than one, or on a load that pads; a load replicating them is not built",
                    landed[dim].size
                )));
            }
        }
        Ok(())
    }
}

impl Moves {
    /// Reads from an input what was planned for a piece of it.
    fn shift(&mut self, piece: &Piece, draft: &Draft) -> Result<(), Refusal> {
        let own = draft.program.shape(piece.value);
        let whole = draft.program.shape(piece.of);
        let seen = self.seen_as.unwrap_or(Few::collect(own.iter().copied())?);
        // The dims the copy sees of the cut one, the outermost first.
        let before: i64 = own[..piece.dim].iter().product();
        let mut outside = 1;
        let mut first = 0;
        while outside < before || seen[first] == 1 && own[piece.dim] > 1 {
            outside *= seen[first];
            first += 1;
        }
        let inner = own[piece.dim] / seen[first];
        if piece.start % inner != 0 || whole[piece.dim] % inner != 0 {
            return Err(Refusal::unbuilt(format!(
                "a piece of {} starts inside a part a view cut its dim in; a load of it is not built",
                draft.program.values[piece.of].name
            )));
        }
        let window = self.window.get_or_insert(Window::along(0, 0, &seen));
        window.start[first].at += piece.start / inner;
        if let Some(seen) = &mut self.seen_as {
            seen[first] = whole[piece.dim] / inner;
        }
        Ok(())
    }
}
