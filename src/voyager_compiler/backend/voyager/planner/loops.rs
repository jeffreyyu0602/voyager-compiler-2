//! Steps 3 and 4: the loops of a kernel, which loop steps each dim of each
//! value, and the tiles worth trying.
use super::moves::{parts_of, regroup, spread, stretched, Load, Part, Parts};
use super::rewrites::Draft;
use crate::backend::voyager::hardware::{gcd, lcm};
use crate::backend::voyager::program::{OpId, OpKind, Pool, Program, Reduction, ValueId};
use crate::backend::voyager::refusal::Refusal;
use crate::codegen::plan::{Condition, Dim, Dims, Few, Loop, Loops, Plan, Steps, Test, Tile};

/// What one dim of a value follows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Entry {
    /// No loop: every tile holds the dim whole.
    Whole,
    Loop(usize),
    /// Element `(i / step) % length` of a loop's index `i`: the dim is one
    /// part of a dim of `of` elements that a view split.
    Digit {
        axis: usize,
        step: i64,
        of: i64,
    },
}
impl Entry {
    pub fn axis(self) -> Option<usize> {
        match self {
            Self::Whole => None,
            Self::Loop(axis) | Self::Digit { axis, .. } => Some(axis),
        }
    }
}

/// The loops of a kernel.
#[derive(Clone, Debug)]
pub struct Space {
    /// How many elements each loop steps over, outermost first.
    pub lengths: Vec<i64>,
    /// The loops no tile may cut.
    pub held: Vec<bool>,
    /// By value.
    follows: Vec<Option<Vec<Entry>>>,
    runs: Vec<Option<Run>>,
}

/// A value that holds only some of a loop's elements: a slice, or a piece of a
/// cat. Its tile is the loop's, and not in proportion to its own length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Run {
    pub axis: usize,
    pub length: i64,
    /// The slice that cuts it and the length of the dim it is cut from, which
    /// the loop counts; None for a piece of a cat.
    pub of: Option<(ValueId, i64)>,
}

/// Where the tiles along a dim lie in a slice of it.
#[derive(Clone, Copy, Debug)]
pub struct Inside {
    /// The steps on which the slice holds the whole tile, None when it holds
    /// none.
    pub whole: Option<Steps>,
    /// The step of the tile the slice ends in, and how much of it is inside.
    pub end: Option<(Condition, i64)>,
}
impl Inside {
    /// None when the slice does not start at a tile.
    pub fn new(tile: &Dim, start: i64, length: i64, plan: &Plan) -> Result<Option<Self>, Refusal> {
        let mut loops = tile.loops.iter();
        let (Some(position), None) = (loops.next(), loops.next()) else {
            return Ok(None);
        };
        if start % tile.size != 0 || tile.hold != 1 || tile.wrap.is_some() {
            return Ok(None);
        }
        let on = |test| Condition {
            loops: Loops::one(position),
            test,
        };
        let end = start + length;
        let (first, last) = (start / tile.size, end / tile.size);
        let mut steps = Steps::default();
        if first > 0 {
            steps.push(on(Test::Above(first - 1)))?;
        }
        if last < plan.loops[position].steps {
            steps.push(on(Test::Below(last)))?;
        }
        let rest = end % tile.size;
        Ok(Some(Self {
            whole: (last > first).then_some(steps),
            end: (rest > 0).then(|| (on(Test::Is(last)), rest)),
        }))
    }
}

/// Where the loops of a kernel start from.
#[derive(Clone, Debug)]
pub struct Start {
    pub lengths: Vec<i64>,
    /// The values whose loops are known.
    pub known: Vec<(ValueId, Vec<Entry>)>,
    /// The ops whose values need none.
    pub done: Vec<OpId>,
    /// A matmul or conv, whose operands get their loops first, and the ops its
    /// own loads do.
    pub product: Option<(OpId, Vec<OpId>)>,
}

impl Space {
    pub fn of(&self, value: ValueId) -> Option<&[Entry]> {
        self.follows.get(value)?.as_deref()
    }
    fn set(&mut self, value: ValueId, follows: Vec<Entry>) {
        if value >= self.follows.len() {
            self.follows.resize(value + 1, None);
        }
        self.follows[value] = Some(follows);
    }
    /// Holds the last loop whole in all that a kernel computes ahead of its
    /// last op, up to the value which that op reads.
    pub fn keep_rows_whole(&mut self, draft: &Draft, value: ValueId) {
        let program = &draft.program;
        if program.main().inputs.contains(&value) {
            return;
        }
        let last = self.lengths.len() - 1;
        let made = program
            .main()
            .order
            .last()
            .map(|&op| &program[op].results[..]);
        for (value, entries) in self.follows.iter_mut().enumerate() {
            if made.is_some_and(|made| made.contains(&value)) {
                continue;
            }
            for entry in entries.iter_mut().flatten() {
                if entry.axis() == Some(last) {
                    *entry = Entry::Whole;
                }
            }
        }
    }
    fn hold(&mut self, entry: Entry) {
        if let Some(axis) = entry.axis() {
            self.held[axis] = true;
        }
    }

    /// What the dims of `to`, another shape of the same elements, follow. A
    /// dim that merges several follows the outermost, and the loops of the
    /// others are held. A part of a dim is a digit of its loop only where
    /// `digits` allows one.
    fn through_view(
        &mut self,
        from: &[i64],
        follows: &[Entry],
        to: &[i64],
        digits: bool,
    ) -> Vec<Entry> {
        let Some(dims) = regroup(&parts_of(from), to) else {
            let long = follows.iter().zip(from).filter(|(_, &length)| length > 1);
            long.for_each(|(&entry, _)| self.hold(entry));
            return vec![Entry::Whole; to.len()];
        };
        let mut result = vec![];
        for parts in &dims {
            result.push(self.merge(from, follows, &dims, parts, digits));
        }
        result
    }

    /// What a dim made of these parts follows.
    fn merge(
        &mut self,
        from: &[i64],
        follows: &[Entry],
        dims: &Parts,
        parts: &[Part],
        digits: bool,
    ) -> Entry {
        let Some((first, others)) = parts.split_first() else {
            return Entry::Whole;
        };
        let was_digit = matches!(follows[first.dim], Entry::Digit { .. });
        if let Some((axis, step, length, of)) = one_run(from, follows, parts) {
            if step == 1 && length == of {
                return Entry::Loop(axis);
            }
            if digits || was_digit {
                return Entry::Digit { axis, step, of };
            }
        }
        others.iter().for_each(|part| self.hold(follows[part.dim]));
        if first.step * first.length == from[first.dim] {
            if was_digit {
                self.hold(follows[first.dim]);
                return Entry::Whole;
            }
            return follows[first.dim];
        }
        // An inner part: the tile then holds whole blocks of it, unless more
        // dims are merged behind it and nothing outside keeps the blocks apart.
        let outside = first.step * first.length;
        let alone = |parts: &Vec<_>| matches!(parts[..], [Part { dim, step, .. }] if (dim, step) == (first.dim, outside));
        let blocks = !digits && !was_digit && first.step == 1 && dims.iter().any(alone);
        if !others.is_empty() && !blocks {
            self.hold(follows[first.dim]);
        }
        Entry::Whole
    }
}

/// Parts that are one run of one loop's dim: the loop, their step, how many
/// elements they hold, and the dim's length.
fn one_run(from: &[i64], follows: &[Entry], parts: &[Part]) -> Option<(usize, i64, i64, i64)> {
    let mut run: Option<(usize, i64, i64, i64)> = None;
    for part in parts.iter().rev() {
        let (axis, scale, of) = match follows[part.dim] {
            Entry::Whole => return None,
            Entry::Loop(axis) => (axis, 1, from[part.dim]),
            Entry::Digit { axis, step, of } => (axis, step, of),
        };
        let step = scale * part.step;
        run = match run {
            None => Some((axis, step, part.length, of)),
            Some((same, inner, length, _)) if same == axis && step == inner * length => {
                Some((axis, inner, length * part.length, of))
            }
            Some(_) => return None,
        };
    }
    run
}

/// Entries of a value of `rank` dims, lined up from the last.
fn lined_up(entries: &[Entry], rank: usize) -> Vec<Entry> {
    let added = rank.saturating_sub(entries.len());
    let missing = std::iter::repeat_n(Entry::Whole, added);
    let kept = &entries[entries.len().saturating_sub(rank)..];
    missing.chain(kept.iter().copied()).collect()
}

/// How the dims of an op's operands and results belong together.
enum Rule {
    /// From the last dim, as broadcasting does.
    LineUp,
    View,
    Permute(Vec<usize>),
    /// These dims are gone, or left with one element.
    Reduce(Vec<usize>, bool),
}

/// Gives every value its loops, from the ones that are known.
pub struct Follower<'a> {
    pub draft: &'a mut Draft,
    space: Space,
    done: Vec<OpId>,
    product: Option<OpId>,
    /// The views that give digits to what they view: those a load does behind
    /// its last move.
    digits: Vec<OpId>,
    /// The views that are given digits: those behind a product that make a
    /// result.
    stored: Vec<OpId>,
}

impl<'a> Follower<'a> {
    pub fn follow(draft: &'a mut Draft, start: Start, loads: &[Load]) -> Result<Space, Refusal> {
        let held = vec![false; start.lengths.len()];
        let mut follower = Self {
            space: Space {
                lengths: start.lengths,
                held,
                follows: vec![None; draft.program.values.len()],
                runs: vec![],
            },
            done: start.done,
            product: start.product.as_ref().map(|&(op, _)| op),
            digits: vec![],
            stored: vec![],
            draft,
        };
        for (value, entries) in start.known {
            follower.space.set(value, entries);
        }
        match start.product {
            Some((op, own)) => {
                follower.stored = follower.views_of_results();
                let factors = follower.draft.program[op].operands().take(2);
                for value in factors.collect::<Vec<_>>() {
                    follower.walk_back(value)?;
                }
                follower.done.extend(own);
            }
            None => {
                let views = loads.iter().flat_map(|load| load.views.iter().copied());
                follower.digits = views.collect();
            }
        }
        while let Some(op) = follower.next()? {
            follower.take(op)?;
        }
        follower.hold_reductions();
        follower.find_runs(loads);
        Ok(follower.space)
    }

    /// The views at the end of what makes a result, each read by the next
    /// alone.
    fn views_of_results(&self) -> Vec<OpId> {
        let program = &self.draft.program;
        let mut views = vec![];
        for result in &self.draft.results {
            let (mut value, mut reader) = (result.value, None);
            while let Some(op) = program.maker(value).filter(|&op| program.is_view(op)) {
                if program.readers(value).any(|other| Some(other) != reader) {
                    break;
                }
                views.push(op);
                reader = Some(op);
                match program.source(op) {
                    Some(source) => value = source,
                    None => break,
                }
            }
        }
        views
    }

    fn known(&self, value: ValueId) -> bool {
        self.space.of(value).is_some()
    }

    /// The values an op reads that loops can step.
    fn operands(&self, op: OpId) -> Vec<ValueId> {
        let operands = self.draft.program[op].operands();
        operands.filter(|&v| !self.draft.is_whole(v)).collect()
    }

    /// The ops without loops, first those a product is computed from.
    fn left(&self) -> Vec<OpId> {
        let program = &self.draft.program;
        let ops = program.main().order.iter().copied();
        let mut left: Vec<OpId> = ops.filter(|op| !self.done.contains(op)).collect();
        if let Some(product) = self.product {
            let front = self.draft.made_from(program[product].operands().collect());
            let made = |op: &OpId| program[*op].results.iter().any(|v| front.contains(v));
            if left.iter().any(made) {
                left.retain(made);
            }
        }
        left
    }

    /// The op whose dims are looked at next: the first whose dims are all
    /// known by its results or operands, else the first with a known value.
    fn next(&mut self) -> Result<Option<OpId>, Refusal> {
        let left = self.left();
        let Some(&first) = left.first() else {
            return Ok(None);
        };
        loop {
            let mut ops = left.iter().copied();
            if let Some(op) = ops.find(|&op| self.is_covered(op)) {
                return Ok(Some(op));
            }
            if self.link_pieces() {
                continue;
            }
            let reached = left.iter().find(|&&op| self.is_reached(op));
            return match reached {
                Some(&op) => Ok(Some(op)),
                None => Err(Refusal::unbuilt(format!(
                    "{}: no op links {} to a value that has loop axes, so nothing says which axis its dims follow",
                    self.draft.name, self.draft.program[first].name
                ))),
            };
        }
    }

    fn is_reached(&self, op: OpId) -> bool {
        let results = &self.draft.program[op].results;
        results.iter().all(|&v| self.known(v)) || self.operands(op).iter().any(|&v| self.known(v))
    }

    fn is_covered(&self, op: OpId) -> bool {
        let program = &self.draft.program;
        let results = &program[op].results;
        if results.iter().all(|&v| self.known(v)) {
            return true;
        }
        let operands = self.operands(op);
        let mut known = operands.iter().filter(|&&v| self.known(v)).peekable();
        if known.peek().is_none() {
            return false;
        }
        let joined = matches!(program[op].kind, OpKind::Cat { .. });
        if joined || !matches!(self.rule(op), Some(Rule::LineUp)) {
            return true;
        }
        let known: Vec<&[i64]> = known.map(|&v| program.shape(v)).collect();
        let shapes = results.iter().map(|&v| program.shape(v));
        let shape = shapes.reduce(|a, b| if b.len() > a.len() { b } else { a });
        let shape = shape.unwrap_or_default();
        (1..=shape.len()).all(|depth| {
            let length = shape[shape.len() - depth];
            let holds = |of: &&[i64]| of.len() >= depth && of[of.len() - depth] == length;
            length == 1 || known.iter().any(holds)
        })
    }

    /// Lets pieces of one result, which no op links, follow the same loops.
    fn link_pieces(&mut self) -> bool {
        let results = &self.draft.results;
        let mut linked = false;
        for piece in results.iter().filter(|r| r.part.is_some()) {
            if self.space.of(piece.value).is_some() {
                continue;
            }
            let same = results.iter().filter(|r| r.result == piece.result);
            let known = same.filter_map(|r| self.space.of(r.value)).next();
            if let Some(entries) = known.map(<[Entry]>::to_vec) {
                self.space.set(piece.value, entries);
                linked = true;
            }
        }
        linked
    }

    fn rule(&self, op: OpId) -> Option<Rule> {
        let program = &self.draft.program;
        if let Some((dims, keep)) = program.reduces(op) {
            return Some(Rule::Reduce(dims, keep));
        }
        Some(match &program[op].kind {
            OpKind::View => Rule::View,
            OpKind::Select { .. } if program.is_view(op) => Rule::View,
            OpKind::Permute { order } => Rule::Permute(order.clone()),
            OpKind::Clone { .. }
            | OpKind::Expand
            | OpKind::Repeat
            | OpKind::Slice { .. }
            | OpKind::Pad { .. }
            | OpKind::Cat { .. }
            | OpKind::Cast
            | OpKind::Softmax { .. }
            | OpKind::Norm { .. }
            | OpKind::Pool(_)
            | OpKind::Activation { .. }
            | OpKind::BlockQuantize { .. } => Rule::LineUp,
            kind if kind.elementwise() => Rule::LineUp,
            _ => return None,
        })
    }

    /// Gives an op's operands and results the loops of those that have them.
    fn take(&mut self, op: OpId) -> Result<(), Refusal> {
        let Some(rule) = self.rule(op) else {
            if self.operands(op).is_empty() {
                self.done.push(op);
                return Ok(());
            }
            let op = &self.draft.program[op];
            return Err(Refusal::unbuilt(format!(
                "{}: no rule maps the dims of {} ({}) onto a kernel's loop axes",
                op.name,
                op.symbol(),
                op.target
            )));
        };
        let results = self.draft.program[op].results.clone();
        for &result in &results {
            if self.known(result) {
                self.walk_back(result)?;
            }
        }
        self.done.push(op);
        if results.iter().all(|&v| self.known(v)) {
            return Ok(());
        }
        let found = match rule {
            Rule::LineUp => self.line_up(op)?,
            rule => {
                self.map_dims(op, rule);
                vec![]
            }
        };
        self.hold_single_blocks(op);
        for value in found {
            self.walk_back(value)?;
        }
        Ok(())
    }

    /// Gives loops to what a value is made from, through the ops not done yet.
    fn walk_back(&mut self, value: ValueId) -> Result<(), Refusal> {
        let mut found = vec![value];
        while let Some(value) = found.pop() {
            let Some(op) = self.draft.program.maker(value) else {
                continue;
            };
            if self.done.contains(&op) {
                continue;
            }
            for (operand, entries) in self.operand_entries(op, value) {
                if let Some(operand) = self.give(op, operand, entries)? {
                    found.push(operand);
                }
            }
        }
        Ok(())
    }

    /// Lets an operand of `op` follow these loops. One that follows others is
    /// read a second time. The value that has them now, if none had.
    fn give(
        &mut self,
        op: OpId,
        operand: ValueId,
        entries: Vec<Entry>,
    ) -> Result<Option<ValueId>, Refusal> {
        let operand = match self.space.of(operand) {
            None => operand,
            Some(old) => {
                let shape = self.draft.program.shape(operand);
                let mut both = old.iter().zip(&entries).zip(shape);
                if both.all(|((old, new), &length)| length == 1 || old == new) {
                    return Ok(None);
                }
                self.draft.read_again(operand, op)?
            }
        };
        self.space.set(operand, entries);
        Ok(Some(operand))
    }

    /// What the operands of an op follow, from what one of its results does.
    fn operand_entries(&mut self, op: OpId, result: ValueId) -> Vec<(ValueId, Vec<Entry>)> {
        let program = &self.draft.program;
        let (Some(rule), Some(entries)) = (self.rule(op), self.space.of(result)) else {
            return vec![];
        };
        let entries = entries.to_vec();
        let operands = self.operands(op);
        let Some(&source) = operands.first() else {
            return vec![];
        };
        let shape = program.shape(result);
        let several = program[op].results.len() > 1;
        if several && shape != program.shape(source) {
            return vec![];
        }
        let from = match rule {
            Rule::View => {
                let (shape, to) = (shape.to_vec(), program.shape(source).to_vec());
                let digits = self.digits.contains(&op);
                self.space.through_view(&shape, &entries, &to, digits)
            }
            Rule::Permute(order) => {
                let mut from = entries.clone();
                order
                    .iter()
                    .zip(entries)
                    .for_each(|(&dim, entry)| from[dim] = entry);
                from
            }
            Rule::Reduce(dims, keep) if !matches!(program[op].kind, OpKind::Pool(_)) => {
                let mut kept = entries.into_iter();
                let rank = program.shape(source).len();
                let entry = |dim| {
                    if !dims.contains(&dim) {
                        return kept.next().unwrap_or(Entry::Whole);
                    }
                    if keep {
                        kept.next();
                    }
                    Entry::Whole
                };
                (0..rank).map(entry).collect()
            }
            _ => {
                let whole_ones = !matches!(
                    program[op].kind,
                    OpKind::Cat { .. } | OpKind::Slice { .. } | OpKind::Pool(_)
                );
                let given = |operand: ValueId| {
                    let shape = program.shape(operand);
                    let mut given = lined_up(&entries, shape.len());
                    for (entry, &length) in given.iter_mut().zip(shape) {
                        if whole_ones && length == 1 {
                            *entry = Entry::Whole;
                        }
                    }
                    (operand, given)
                };
                let fits = |operand: &ValueId| program.shape(*operand).len() <= entries.len();
                return operands.into_iter().filter(fits).map(given).collect();
            }
        };
        vec![(source, from)]
    }

    /// Lines an op's operands and results up from the last dim. The operands
    /// that had no loops.
    fn line_up(&mut self, op: OpId) -> Result<Vec<ValueId>, Refusal> {
        let operands = self.operands(op);
        let program = &self.draft.program;
        // The one with the most dims leads, of those rather a computed one.
        let mut leader: Option<((usize, bool), ValueId)> = None;
        for &operand in operands.iter().filter(|&&v| self.known(v)) {
            let rank = (
                program.shape(operand).len(),
                self.draft.is_computed(operand),
            );
            if leader.is_none_or(|(best, _)| rank > best) {
                leader = Some((rank, operand));
            }
        }
        let Some((_, leader)) = leader else {
            return Ok(vec![]);
        };
        let mut entries = self.space.of(leader).unwrap_or_default().to_vec();
        for &operand in &operands {
            let Some(own) = self.space.of(operand) else {
                continue;
            };
            let shape = program.shape(operand);
            for (depth, (&entry, &length)) in own.iter().zip(shape).rev().enumerate() {
                let dim = entries.len() - 1 - depth;
                if length > 1 && entries[dim] == Entry::Whole && !entries.contains(&entry) {
                    entries[dim] = entry;
                }
            }
        }
        let mut found = vec![];
        for operand in operands {
            let rank = self.draft.program.shape(operand).len();
            found.extend(self.give(op, operand, lined_up(&entries, rank))?);
        }
        for &result in &self.draft.program[op].results {
            let rank = self.draft.program.shape(result).len();
            self.space.set(result, lined_up(&entries, rank));
        }
        Ok(found)
    }

    /// Gives the results of a view, permute or reduction the source's loops.
    fn map_dims(&mut self, op: OpId, rule: Rule) {
        let program = &self.draft.program;
        let Some(source) = program.source(op) else {
            return;
        };
        let Some(entries) = self.space.of(source).map(<[Entry]>::to_vec) else {
            return;
        };
        for &result in &program[op].results {
            if self.known(result) {
                continue;
            }
            let to = match &rule {
                Rule::Permute(order) => order.iter().map(|&dim| entries[dim]).collect(),
                Rule::Reduce(dims, keep) => {
                    let entry = |(dim, &entry)| match (dims.contains(&dim), keep) {
                        (false, _) => Some(entry),
                        (true, true) => Some(Entry::Whole),
                        (true, false) => None,
                    };
                    entries.iter().enumerate().filter_map(entry).collect()
                }
                _ => {
                    let (from, to) = (program.shape(source), program.shape(result));
                    let digits = self.stored.contains(&op);
                    self.space.through_view(from, &entries, to, digits)
                }
            };
            self.space.set(result, to);
        }
    }

    /// One scale for a whole dim keeps the dim's loop whole.
    fn hold_single_blocks(&mut self, op: OpId) {
        let program = &self.draft.program;
        let OpKind::BlockQuantize { blocks, .. } = &program[op].kind else {
            return;
        };
        let Some(source) = program.source(op) else {
            return;
        };
        let shape = program.shape(source);
        // A value read whole has no loops.
        let Some(entries) = self.space.of(source).map(<[Entry]>::to_vec) else {
            return;
        };
        for &result in &program[op].results {
            let scales = program.shape(result);
            if scales.len() != shape.len() {
                continue;
            }
            for &dim in &blocks.dims {
                if shape[dim] > 1 && scales[dim] == 1 {
                    self.space.hold(entries[dim]);
                }
            }
        }
    }

    /// Holds the loops of a reduction that no running value crosses: one the
    /// reducer does not compute, or whose result meets a value that still
    /// steps them.
    fn hold_reductions(&mut self) {
        let program = &self.draft.program;
        let mut held = vec![];
        for (at, &op) in program.main().order.iter().enumerate() {
            let Some((dims, _)) = program.reduces(op) else {
                continue;
            };
            // A value read whole has no loops.
            let entries = program.source(op).and_then(|source| self.space.of(source));
            let Some(entries) = entries else {
                continue;
            };
            let axes: Vec<Entry> = dims.iter().map(|&dim| entries[dim]).collect();
            let carried =
                matches!(program[op].kind, OpKind::Reduce { how, .. } if how != Reduction::Other);
            let steps = |v: ValueId| {
                let entries = self.space.of(v).unwrap_or_default();
                entries
                    .iter()
                    .any(|&e| e != Entry::Whole && axes.contains(&e))
            };
            let mut reduced = program[op].results.clone();
            let mut meets = false;
            for &reader in &program.main().order[at + 1..] {
                if program[reader].operands().any(|v| reduced.contains(&v)) {
                    let mut beside = program[reader].operands().filter(|v| !reduced.contains(v));
                    meets |= beside.any(steps);
                    reduced.extend(&program[reader].results);
                }
            }
            if !carried || meets {
                held.extend(axes);
            }
        }
        held.into_iter().for_each(|entry| self.space.hold(entry));
    }

    /// Finds the values that hold a run of a loop: first the results that are
    /// slices, then the slices of values an op makes with all that is lined up
    /// with them, then the pieces of the cats.
    fn find_runs(&mut self, loads: &[Load]) {
        let program = &self.draft.program;
        let loaded: Vec<OpId> = loads.iter().flat_map(|load| load.ops.clone()).collect();
        let mut runs = vec![None; program.values.len()];
        for result in &self.draft.results {
            let mut names = vec![];
            let mut value = result.value;
            while let Some(op) = program.maker(value) {
                names.push(value);
                if !program.is_view(op) {
                    if let Some(run) = self.run_of_slice(op, &loaded) {
                        names.into_iter().for_each(|name| runs[name] = Some(run));
                    }
                    break;
                }
                match program.source(op) {
                    Some(source) => value = source,
                    None => break,
                }
            }
        }
        for &op in &program.main().order {
            if program.is_view(op) {
                continue;
            }
            let Some(run) = self.run_of_slice(op, &loaded) else {
                continue;
            };
            let slice = program[op].results[0];
            runs[slice] = Some(run);
            let mut found = vec![slice];
            while let Some(value) = found.pop() {
                let linked = program.readers(value).chain(program.maker(value));
                let by_block =
                    |op: &OpId| matches!(program[*op].kind, OpKind::BlockQuantize { .. });
                for op in linked.filter(|op| !by_block(op)) {
                    let results = program[op].results.iter().copied();
                    for linked in program[op].operands().chain(results) {
                        if runs[linked].is_none() && self.follows(linked, run.axis, run.length) {
                            runs[linked] = Some(run);
                            found.push(linked);
                        }
                    }
                }
            }
        }
        for &op in &program.main().order {
            let OpKind::Cat { dim } = program[op].kind else {
                continue;
            };
            let joined = self.space.of(program[op].results[0]);
            let Some(axis) = joined.and_then(|entries| entries[dim].axis()) else {
                continue;
            };
            for piece in program[op].operands() {
                let run = Run {
                    axis,
                    length: program.shape(piece)[dim],
                    of: None,
                };
                let load = loads.iter().find(|load| load.value == piece);
                for value in load.map(|load| load.input).into_iter().chain([piece]) {
                    runs[value].get_or_insert(run);
                }
            }
        }
        self.space.runs = runs;
    }

    /// Whether a value steps this loop along a dim of this length.
    fn follows(&self, value: ValueId, axis: usize, length: i64) -> bool {
        let shape = self.draft.program.shape(value);
        let entries = self.space.of(value).unwrap_or_default();
        let mut dims = entries.iter().zip(shape);
        dims.any(|dim| dim == (&Entry::Loop(axis), &length))
    }

    /// The run a slice of step 1 is of its source's loop. A slice of an input
    /// or, in a run, of what a load makes is none, nor is one as long as the
    /// loop.
    fn run_of_slice(&self, op: OpId, loaded: &[OpId]) -> Option<Run> {
        let program = &self.draft.program;
        let OpKind::Slice { dim, step: 1, .. } = program[op].kind else {
            return None;
        };
        let source = program.source(op)?;
        let made = loaded.contains(&program.maker(source)?);
        let axis = self.space.of(source)?[dim].axis()?;
        let slice = program[op].results[0];
        let own = program.shape(slice)[dim];
        if made != loaded.contains(&op) || own == self.space.lengths[axis] {
            return None;
        }
        // The loop counts the elements in front of the first cut.
        let mut length = program.shape(source)[dim];
        let mut sources = vec![(source, length)];
        while let Some((value, own)) = sources.pop() {
            length = length.max(own);
            let Some(op) = program.maker(value) else {
                continue;
            };
            let cut = matches!(program[op].kind, OpKind::Slice { .. });
            if cut && loaded.contains(&op) {
                continue;
            }
            for operand in program[op].operands() {
                let entries = self.space.of(operand).unwrap_or_default();
                let mut dims = entries.iter().zip(program.shape(operand));
                let same =
                    dims.find(|&(&entry, &n)| entry == Entry::Loop(axis) && (cut || n == own));
                sources.extend(same.map(|(_, &n)| (operand, n)));
            }
        }
        Some(Run {
            axis,
            length: own,
            of: Some((slice, length)),
        })
    }
}

/// The value whose dims are the loops of a kernel: what its first norm,
/// softmax, pool or product makes, else the widest of its ends.
pub fn anchor(draft: &Draft) -> Result<ValueId, Refusal> {
    let program = &draft.program;
    let product = |op: &OpId| matches!(program[*op].kind, OpKind::Gemm(_) | OpKind::Conv(_));
    let dequantize = |op: &OpId| matches!(program[*op].kind, OpKind::Dequantize(_));
    let first = program
        .main()
        .order
        .iter()
        .copied()
        .find(|op| !dequantize(op));
    let first = first.filter(|&op| {
        matches!(
            program[op].kind,
            OpKind::Norm { .. } | OpKind::Softmax { .. } | OpKind::Pool(_)
        )
    });
    let strong = program.main().order.iter().copied().find(product).or(first);
    let ends = ends(draft, strong);
    let size = |v: ValueId| (program.values[v].elements(), program.shape(v).len());
    if let Some(strong) = strong {
        let result = program[strong].results[0];
        let mut best = result;
        for end in ends {
            if size(end).0 > size(best).0 && spreads(program, result, end) {
                best = end;
            }
        }
        return Ok(best);
    }
    let widest = ends
        .into_iter()
        .reduce(|best, end| if size(end) > size(best) { end } else { best });
    widest.ok_or_else(|| {
        Refusal::invalid(format!(
            "{}: The kernel has no stream to iterate over",
            draft.name
        ))
    })
}

/// Where the kernel's streams end: at the input of each reduction, and at each
/// result not made from reduced values alone.
fn ends(draft: &Draft, strong: Option<OpId>) -> Vec<ValueId> {
    let program = &draft.program;
    let elements = |v: ValueId| program.values[v].elements();
    let mut reduced: Vec<ValueId> = vec![];
    let mut ends: Vec<ValueId> = vec![];
    for &op in &program.main().order {
        let results = &program[op].results;
        let reduces = matches!(program[op].kind, OpKind::Reduce { .. } | OpKind::Pool(_));
        if reduces && Some(op) != strong {
            reduced.extend(results);
            ends.extend(program.source(op));
            continue;
        }
        let widest = program[op]
            .operands()
            .filter(|v| reduced.contains(v))
            .map(elements)
            .max();
        let narrow = widest.is_some_and(|widest| {
            let beside = |v: ValueId| {
                program.maker(v).is_none() && (draft.is_whole(v) || elements(v) <= widest)
            };
            results.iter().all(|&v| elements(v) <= widest)
                && program[op]
                    .operands()
                    .all(|v| reduced.contains(&v) || beside(v))
        });
        if narrow {
            reduced.extend(results);
        } else if let (OpKind::BlockQuantize { .. }, Some(source)) =
            (&program[op].kind, program.source(op))
        {
            let scales = results
                .iter()
                .filter(|&&v| program.shape(v) != program.shape(source));
            let known = reduced.len();
            reduced.extend(scales);
            if reduced.len() > known {
                ends.push(source);
            }
        }
    }
    for result in &draft.results {
        if reduced.contains(&result.value) {
            continue;
        }
        let quantize = program
            .maker(result.value)
            .filter(|&op| matches!(program[op].kind, OpKind::BlockQuantize { .. }));
        let quantized = quantize.and_then(|op| program.source(op));
        ends.push(quantized.unwrap_or(result.value));
    }
    let mut distinct: Vec<ValueId> = vec![];
    for end in ends {
        if !reduced.contains(&end) && !distinct.contains(&end) {
            distinct.push(end);
        }
    }
    let mut stripped: Vec<ValueId> = distinct
        .into_iter()
        .map(|end| in_front_of_moves(draft, end))
        .collect();
    if let Some(strong) = strong {
        let sources = draft.made_from(program[strong].operands().collect());
        stripped.retain(|end| !sources.contains(end));
    }
    stripped
}

/// The value an end only rearranges, when a permute is among what it does.
fn in_front_of_moves(draft: &Draft, end: ValueId) -> ValueId {
    let program = &draft.program;
    let plain = |op: OpId| {
        let kind = &program[op].kind;
        kind.elementwise() || matches!(kind, OpKind::Cast | OpKind::BlockQuantize { .. })
    };
    let read = |v| program.readers(v).count() + usize::from(draft.returns(v));
    if read(end) > 1 && !program.readers(end).all(plain) {
        return end;
    }
    let mut value = end;
    let mut permuted = false;
    while let Some(op) = program.maker(value) {
        let Some(source) = program.source(op) else {
            break;
        };
        let moves = match program[op].kind {
            OpKind::Permute { .. } => true,
            OpKind::View | OpKind::Select { .. } => {
                program.is_view(op) && program.shape(source) != program.shape(value)
            }
            _ => false,
        };
        if !moves || value != end && read(value) != 1 {
            break;
        }
        permuted |= matches!(program[op].kind, OpKind::Permute { .. });
        value = source;
    }
    if permuted {
        value
    } else {
        end
    }
}

/// Whether `end` repeats the elements of `value` along dims of its own and
/// keeps their order.
fn spreads(program: &Program, value: ValueId, end: ValueId) -> bool {
    let mut parts: Vec<Option<Parts>> = vec![None; program.values.len()];
    parts[value] = Some(parts_of(program.shape(value)));
    for &op in &program.main().order {
        let kind = &program[op].kind;
        // Of these only the input goes on: a scale or bias is read by dims of
        // its own.
        let carriers = match kind {
            OpKind::Norm { .. } | OpKind::Quantize(_) | OpKind::Dequantize(_) => 1,
            _ => usize::MAX,
        };
        let Some((source, held)) = program[op]
            .operands()
            .take(carriers)
            .find_map(|v| Some((v, parts[v].clone()?)))
        else {
            continue;
        };
        let result = program[op].results[0];
        let after = match kind {
            OpKind::Permute { .. } | OpKind::View | OpKind::Expand => spread(program, op, &held),
            OpKind::Softmax { .. } | OpKind::Norm { .. } | OpKind::Cast => Some(held),
            _ if program.is_view(op) || kind.elementwise() => {
                stretched(program.shape(source), program.shape(result), &held)
            }
            _ => None,
        };
        parts[result] = after;
    }
    let Some(parts) = &parts[end] else {
        return false;
    };
    let mixed = |dim: &Vec<Part>| dim.iter().any(|p| p.step == 0) && dim.iter().any(|p| p.step > 0);
    let kept: Vec<Part> = parts
        .iter()
        .flatten()
        .copied()
        .filter(|p| p.step > 0)
        .collect();
    !parts.iter().any(mixed) && kept.iter().map(|p| (p.dim, -p.step)).is_sorted()
}

/// The loops of a plan, the outermost first.
pub type Nest = Few<Loop>;

/// One way to cut a kernel: what one step holds, per loop, and the nest over
/// it.
#[derive(Clone, Copy, Debug)]
pub struct Tiling {
    pub tile: Dims,
    pub nest: Nest,
}

/// Which tiles of a kernel are worth trying.
#[derive(Clone, Debug)]
pub struct Limits {
    /// The loops a tile may cut, the one listed slowest first.
    pub axes: Vec<usize>,
    /// Per loop, what its tile is a multiple of.
    pub multiples: Vec<i64>,
    /// Per loop, its longest tile, and the only one of a loop that may not be
    /// cut.
    pub largest: Vec<i64>,
    /// Tried in turn: the place in `axes` from which on all are held whole.
    /// The first try with a plan ends the search.
    pub whole_from: Vec<Option<usize>>,
}

impl Limits {
    /// The dims a pass needs whole are held whole, with all behind them, and
    /// the last dim of a value is cut in whole vectors.
    pub fn of_vector(draft: &Draft, space: &Space, loads: &[Load], lanes: i64) -> Self {
        let program = &draft.program;
        let moved = |op: &OpId| loads.iter().any(|load| load.ops.contains(op));
        let ops = || program.main().order.iter().copied().filter(|op| !moved(op));
        let mut multiples = space.multiples(draft, loads);
        for op in ops() {
            let results = program[op].results.iter().copied();
            for value in program[op].operands().chain(results) {
                let last = program.shape(value).last().filter(|&&length| length > 1);
                let entry = space.of(value).and_then(|entries| entries.last());
                let (axis, vector) = match (last, entry) {
                    (Some(_), Some(&Entry::Loop(axis))) => (axis, lanes),
                    (Some(_), Some(&Entry::Digit { axis, step, .. })) => (axis, lanes * step),
                    _ => continue,
                };
                multiples[axis] = lcm(multiples[axis], vector);
            }
        }
        let carried = |op: OpId| matches!(program[op].kind, OpKind::Reduce { how, .. } if how != Reduction::Other);
        let held = |op: OpId| {
            // Each step folds what it permutes for a reduction, and the partial
            // results carry over the steps.
            let result = program[op].results[0];
            let permutes = matches!(program[op].kind, OpKind::Permute { .. });
            if permutes && !draft.returns(result) && program.readers(result).all(carried) {
                return None;
            }
            let source = program[op].operands().find(|&v| !draft.is_whole(v))?;
            let entries = space.of(source)?;
            let axes = held_dims(program, op, program.shape(source)).into_iter();
            axes.filter_map(|dim| entries.get(dim)?.axis()).min()
        };
        let reduces = ops().any(|op| program.reduces(op).is_some());
        let last = space.lengths.len().checked_sub(1);
        Self {
            axes: (0..space.lengths.len()).collect(),
            multiples,
            largest: space.lengths.clone(),
            whole_from: match ops().filter_map(held).min() {
                Some(axis) => vec![Some(axis)],
                None if reduces => vec![None],
                None => vec![last, None],
            },
        }
    }

    /// A max pool cuts every dim and an adaptive one its batch and channels.
    pub fn of_pool(draft: &Draft, space: &Space, pool: &Pool, lanes: i64) -> Self {
        const CHANNELS: usize = 3;
        let mut multiples = space.multiples(draft, &[]);
        multiples[CHANNELS] = lcm(multiples[CHANNELS], lanes);
        Self {
            axes: if pool.adaptive {
                vec![0, CHANNELS]
            } else {
                (0..=CHANNELS).collect()
            },
            multiples,
            largest: space.lengths.clone(),
            whole_from: vec![(!pool.adaptive && !pool.max).then_some(0)],
        }
    }

    /// The tiles of one try, the largest first, the last of `axes` fastest.
    pub fn tiles(&self, lengths: &[i64], whole_from: Option<usize>) -> Vec<Vec<i64>> {
        let mut tiles = vec![self.largest.clone()];
        for (place, &axis) in self.axes.iter().enumerate() {
            let length = lengths[axis];
            let whole = whole_from.is_some_and(|first| place >= first);
            let fits = |size: &i64| length % size == 0 && size % self.multiples[axis] == 0;
            let mut sizes: Vec<i64> = vec![length];
            if !whole && (1..=length).any(|size| fits(&size)) {
                sizes = (1..=length).rev().filter(fits).collect();
            }
            sizes.retain(|&size| size <= self.largest[axis]);
            let cut = |tile: &Vec<i64>| {
                let mut cuts = vec![tile.clone(); sizes.len()];
                for (cut, &size) in cuts.iter_mut().zip(&sizes) {
                    cut[axis] = size;
                }
                cuts
            };
            tiles = tiles.iter().flat_map(cut).collect();
        }
        tiles
    }
}

/// The dims of its first operand that an op of a pass needs whole.
fn held_dims(program: &Program, op: OpId, shape: &[i64]) -> Vec<usize> {
    let kind = &program[op].kind;
    if let Some((dims, _)) = program.reduces(op) {
        let carried = matches!(kind, OpKind::Reduce { how, .. } if *how != Reduction::Other);
        return if carried { vec![] } else { dims };
    }
    match kind {
        OpKind::Cat { dim } | OpKind::Softmax { dim, .. } => vec![*dim],
        OpKind::Slice { dim, .. } if !program.is_view(op) => vec![*dim],
        OpKind::Norm { dims, .. } => (shape.len() - dims..shape.len()).collect(),
        OpKind::Permute { order } => {
            let long = |dim: &usize| shape[*dim] > 1;
            let after = order.iter().copied().filter(long);
            let before = (0..shape.len()).filter(long);
            after
                .zip(before)
                .filter(|(to, from)| to != from)
                .map(|(to, _)| to)
                .collect()
        }
        _ => vec![],
    }
}

impl Space {
    /// The part of a value that one step holds. A dim takes as much of its own
    /// length as the tile takes of its loop, and all of it where it has none.
    pub fn tile(&self, program: &Program, value: ValueId, plan: &Plan) -> Result<Tile, Refusal> {
        let name = &program.values[value].name;
        let run = self.runs.get(value).copied().flatten();
        let mut tile = Tile::default();
        for (dim, &size) in program.shape(value).iter().enumerate() {
            let entry = self.of(value).map_or(Entry::Whole, |entries| entries[dim]);
            let mut part = self.dim(name, entry, size, run, plan)?;
            if let (Entry::Digit { axis, step, of }, Some(run)) = (entry, run) {
                if run.axis == axis && step * size == of {
                    // Also when the tile holds the run whole: it lies on some
                    // steps of its loop alone.
                    part.loops = plan.loops_of(axis);
                }
            }
            tile.push(part)?;
        }
        Ok(tile)
    }

    /// The part one step holds of a part of a dim: `length` elements that are
    /// `inner` apart.
    pub fn digit(
        &self,
        program: &Program,
        (value, dim): (ValueId, usize),
        inner: i64,
        length: i64,
        plan: &Plan,
    ) -> Result<Dim, Refusal> {
        let of = program.shape(value)[dim];
        let entry = match self.of(value).map(|entries| entries[dim]) {
            None | Some(Entry::Whole) => Entry::Whole,
            Some(Entry::Loop(axis)) => Entry::Digit {
                axis,
                step: inner,
                of,
            },
            Some(Entry::Digit { axis, step, of }) => Entry::Digit {
                axis,
                step: step * inner,
                of,
            },
        };
        let run = self.runs.get(value).copied().flatten();
        let name = &program.values[value].name;
        self.dim(name, entry, length, run, plan)
    }

    /// The slice of a dim the tile cuts that a value is, or is lined up with,
    /// and the loop that steps it.
    pub fn moving_slice(&self, value: ValueId, plan: &Plan) -> Option<(ValueId, usize)> {
        let run = self.runs.get(value).copied().flatten()?;
        let cut = plan.tile[run.axis] < self.lengths[run.axis];
        run.of.filter(|_| cut).map(|(slice, _)| (slice, run.axis))
    }
    /// The dim of a view that holds a dim of the value it regroups, or the
    /// outermost part of it, and how many of its elements one of its own takes.
    pub fn holds(
        &self,
        program: &Program,
        view: ValueId,
        (value, dim): (ValueId, usize),
    ) -> Option<(usize, i64)> {
        let part = |entry: Entry, length: i64| match entry {
            Entry::Whole => None,
            Entry::Loop(axis) => Some((axis, 1, length)),
            Entry::Digit { axis, step, of } => Some((axis, step, of)),
        };
        let length = program.shape(value)[dim];
        let (axis, inner, _) = part(self.of(value)?[dim], length)?;
        let shape = program.shape(view);
        let mut entries = self.of(view)?.iter().enumerate();
        entries.find_map(|(at, &entry)| {
            let (along, step, of) = part(entry, shape[at])?;
            let outermost = step * shape[at] == of;
            (along == axis && outermost).then_some((at, step / inner))
        })
    }

    fn dim(
        &self,
        name: &str,
        entry: Entry,
        size: i64,
        run: Option<Run>,
        plan: &Plan,
    ) -> Result<Dim, Refusal> {
        const TILES: &str = "(decided: fusion README, One loop per kernel, Tiles)";
        let whole = Dim {
            size,
            ..Dim::default()
        };
        let Some(axis) = entry.axis() else {
            return Ok(whole);
        };
        let run = run.filter(|run| run.axis == axis);
        let (tile, length) = (plan.tile[axis], self.lengths[axis]);
        let along = Dim {
            loops: plan.loops_of(axis),
            ..whole
        };
        let Entry::Digit { step, of, .. } = entry else {
            if tile == length {
                return Ok(along);
            }
            // One element for all of the axis is there on every step.
            if size == 1 && run.is_none() {
                return Ok(whole);
            }
            // A run takes what the loop does of the dim it is cut from.
            let counted = run.map_or(size, |run| {
                run.of.map_or(length, |(_, length)| length) * size / run.length
            });
            if tile * counted % length != 0 {
                let of = match run {
                    Some(_) => format!("a run ({counted} along it)"),
                    None => format!("{name} ({counted} along it) {TILES}"),
                };
                return Err(Refusal::limit(format!(
                    "a tile of {tile} along an axis of {length} cuts a block of {of}"
                )));
            }
            return Ok(Dim {
                size: size.min(tile * counted / length),
                ..along
            });
        };
        if run.is_some() && tile == length {
            return Ok(whole);
        }
        let (cut, all) = run.map_or((tile, length), |run| (tile.min(run.length), run.length));
        if of * cut % all != 0 {
            return Err(Refusal::limit(format!(
                "a tile of {tile} along an axis of {all} cuts a block of {name} ({of} along it) {TILES}"
            )));
        }
        let span = of * cut / all;
        let outermost = step * size == of;
        let wrap = |blocks| (!outermost).then_some(blocks);
        if span % (step * size) == 0 {
            return Ok(whole);
        }
        if step % span == 0 {
            return Ok(Dim {
                size: 1,
                hold: step / span,
                wrap: wrap(size),
                ..along
            });
        }
        if span % step == 0 && size % (span / step) == 0 {
            return Ok(Dim {
                size: span / step,
                wrap: wrap(size / (span / step)),
                ..along
            });
        }
        Err(Refusal::limit(format!(
            "a tile of {tile} along an axis of {all} holds no whole blocks of {name}'s dim of {size}, a digit of it (one element per {step} along it) {TILES}"
        )))
    }

    /// What each loop's tile must be a multiple of, so that no value's blocks
    /// are cut.
    pub fn multiples(&self, draft: &Draft, loads: &[Load]) -> Vec<i64> {
        let program = &draft.program;
        let lengths = self.lengths.iter().zip(&self.held);
        let whole = lengths.map(|(&length, &held)| if held { length } else { 1 });
        let mut multiples: Vec<i64> = whole.collect();
        let padded = |value| {
            let mut loads = loads.iter().filter(|load| load.input == value);
            loads.any(|load| load.moves.copy.pad.is_some())
        };
        // What a window slides over is longer than the loop.
        let slides = |place: usize, op: OpId| match program[op].kind {
            OpKind::Pool(_) => place == 0,
            _ => matches!(program[op].kind, OpKind::Conv(_)),
        };
        let mut ops = program.main().order.iter().copied().enumerate();
        let window = ops.find(|&(place, op)| slides(place, op));
        let slid = window.and_then(|(_, op)| program.source(op));
        let mut slid: Vec<ValueId> = slid.into_iter().collect();
        for &op in program.main().order.iter().rev() {
            // An op with several results is not looked through.
            if matches!(program[op].results[..], [one] if slid.contains(&one)) {
                slid.extend(program[op].operands());
            }
        }
        for (value, entries) in self.follows.iter().enumerate() {
            let run = self.runs.get(value).is_some_and(Option::is_some);
            if run || slid.contains(&value) || padded(value) {
                continue;
            }
            let entries = entries.iter().flatten();
            for (&entry, &length) in entries.zip(program.shape(value)) {
                if let (Entry::Loop(axis), true) = (entry, length > 1) {
                    let block = self.lengths[axis] / gcd(length, self.lengths[axis]);
                    multiples[axis] = lcm(multiples[axis], block);
                }
            }
        }
        multiples
    }
}
