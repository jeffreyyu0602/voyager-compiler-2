//! The program around its loop nests: a result is written where the program
//! keeps it, a view is an address and no copy, and an op done twice is done
//! once.
//!
//! A value *names* a buffer when it lies in it: the buffer itself, a window or
//! another shape of a name, and what an op gives back that wrote into one. All
//! rules here look at one body at a time: what the bodies around it make is a
//! buffer of its own to it, as an input is.
use crate::planner::rewrites::{name_of, Names};
use crate::program::{
    Arg, Args, Arithmetic, BodyId, Layer, LayerId, Memory, Op, OpId, OpKind, Program, Source, Step,
    Value, ValueId,
};
use crate::refusal::Refusal;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

/// The `space` argument of a buffer.
const DRAM: i64 = 3;
const CHIP: i64 = 2;

const COPY: &str = "aten.copy_.default";
const SLICE: &str = "aten.slice.Tensor";
const SELECT: &str = "aten.select.int";

/// Has what lies in one buffer written there: the results of a branch of the
/// model, and a tensor with a part of it replaced, where nothing needs the old
/// contents any more.
pub fn store_in_place(program: &mut Program) -> Result<(), Refusal> {
    let mut editor = Editor::new(program);
    for op in editor.order(0) {
        if let OpKind::Branch { yes, no } = editor.program[op].kind {
            editor.keep_results(op, [yes, no]);
        }
    }
    let order = editor.order(0);
    // What the program copies back into, it may write earlier too.
    let kept = order.iter().filter_map(|&op| {
        let op = &editor.program[op];
        let into = op.operands().next().filter(|_| op.symbol() == "copy_")?;
        editor.program.maker(into).is_none().then_some(into)
    });
    let kept: HashSet<ValueId> = kept.collect();
    for op in order {
        if let OpKind::Branch { yes, no } = editor.program[op].kind {
            editor.store_in_branch(op, [yes, no], &kept)?;
            let mut results = editor.program[op].results.iter();
            if !results.any(|&v| editor.is_read(v)) {
                editor.program[op].results.clear();
                for side in [yes, no] {
                    editor.program.bodies[side].results.clear();
                }
            }
        }
    }
    editor.store_parts(0, &kept);
    editor.finish();
    Ok(())
}

/// Turns views into windows, and has the pieces of a cat, the results copied
/// into the program's state and the rows written into a cache stored in the
/// window where they are kept: by the nest that makes them, else by the CPU.
pub fn views_to_windows(program: &mut Program) -> Result<(), Refusal> {
    let mut editor = Editor::new(program);
    for op in editor.order(0) {
        if !matches!(editor.program[op].kind, OpKind::Host { computes: false }) {
            continue;
        }
        match editor.program.kind(op)? {
            OpKind::Select { dim } => editor.select(op, dim),
            OpKind::Slice { dim, start, step } => editor.slice(op, dim, start, step),
            OpKind::Cat { dim } => editor.join(op, dim),
            _ if editor.program[op].symbol() == "copy_" => editor.keep_copy(op)?,
            _ => {}
        }
    }
    for body in 0..editor.program.bodies.len() {
        editor.restate_windows(body)?;
        for op in editor.order(body) {
            let op_is = &editor.program[op];
            if op_is.symbol() == "index_put_" {
                editor.keep_rows(op)?;
            } else if let Some(into) = op_is.written_in_place() {
                editor.written(op, into)?;
            }
        }
    }
    editor.finish();
    Ok(())
}

/// Has an op of a body that does what an earlier one did give way to it.
///
/// An op that reads the contents of a buffer repeats another only while nothing
/// writes the buffer. A window reads no contents, nor does arithmetic on
/// numbers.
pub fn merge_repeats(program: &mut Program) {
    let run = program.run_order();
    let home: HashMap<OpId, BodyId> = run.iter().map(|&(body, op)| (op, body)).collect();
    let stores = run.iter().map(|&(_, op)| &program[op]);
    let stores = stores.filter(|op| op.kind == OpKind::Insert);
    let mut stored: HashSet<ValueId> = stores.filter_map(|op| op.operands().next()).collect();
    let mut instead: Vec<ValueId> = (0..program.values.len()).collect();
    // Each body behind the one around it.
    let inner = run.iter().flat_map(|&(_, op)| program[op].bodies());
    let bodies: Vec<_> = std::iter::once(0).chain(inner).collect();
    for body in bodies {
        // The buffer a value of this body lies in.
        let buffer = |program: &Program, mut value: ValueId| {
            let is_here = |v: ValueId| program.maker(v).is_some_and(|op| home[&op] == body);
            while let Some(source) = program.lies_in(value).filter(|_| is_here(value)) {
                value = source;
            }
            value
        };
        // By buffer: where it is written last.
        let mut written: HashMap<ValueId, usize> = HashMap::new();
        // By operands: the ops that read them, each with its place.
        let mut done: HashMap<Vec<ValueId>, Vec<(OpId, usize)>> = HashMap::new();
        let mut order = vec![];
        for op in std::mem::take(&mut program.bodies[body].order) {
            program[op].rename(|v| instead[v]);
            let place = order.len();
            order.push(op);
            for into in may_write(program, op) {
                written.insert(buffer(program, instead[into]), place);
            }
            if !may_repeat(&program[op].kind) {
                continue;
            }
            let operands: Vec<_> = program[op].operands().collect();
            let reads_contents = !program[op]
                .results
                .iter()
                .any(|&v| program.lies_in(v).is_some());
            let read: Vec<_> = operands.iter().map(|&v| buffer(program, v)).collect();
            let alike = done.entry(operands).or_default();
            let Some(first) = alike
                .iter_mut()
                .find(|(first, _)| do_the_same(program, *first, op))
            else {
                alike.push((op, place));
                continue;
            };
            let since = |buffer: &ValueId| written.get(buffer).is_some_and(|&at| at > first.1);
            if reads_contents && read.iter().any(since) {
                *first = (op, place);
                continue;
            }
            let pairs = program[op].results.iter().zip(&program[first.0].results);
            // A value is stored in one place.
            if pairs
                .clone()
                .any(|(new, old)| stored.contains(new) && stored.contains(old))
            {
                continue;
            }
            for (&new, &old) in pairs {
                instead[new] = old;
                if stored.contains(&new) {
                    stored.insert(old);
                }
            }
            order.pop();
        }
        let body = &mut program.bodies[body];
        body.order = order;
        body.results
            .iter_mut()
            .for_each(|arg| arg.rename(&|v| instead[v]));
    }
    let steps = program.steps();
    program.renumber(&steps);
}

/// What an op writes into, or may: a branch or a group of ops takes its buffers
/// for either.
fn may_write(program: &Program, op: OpId) -> Vec<ValueId> {
    match &program[op].kind {
        OpKind::Insert | OpKind::Load(_) | OpKind::Store(_) => {
            program[op].args.get("dst").id().into_iter().collect()
        }
        OpKind::Loop { .. } | OpKind::Branch { .. } => program.reads(op).into_iter().collect(),
        OpKind::Pass(pass) if !pass.scratch.is_empty() || program.is_group(pass) => {
            program.reads(op).into_iter().collect()
        }
        _ => vec![],
    }
}
fn may_repeat(kind: &OpKind) -> bool {
    !matches!(
        kind,
        OpKind::Buffer { .. }
            | OpKind::Insert
            | OpKind::Load(_)
            | OpKind::Store(_)
            | OpKind::Loop { .. }
            | OpKind::Branch { .. }
            | OpKind::Pass(_)
    )
}
/// Whether two ops that read the same values do the same with them. A layer
/// computes its own numbers, since it may be run alone.
fn do_the_same(program: &Program, one: OpId, other: OpId) -> bool {
    let (a, b) = (&program[one], &program[other]);
    let stored = |op: &Op| {
        op.results
            .iter()
            .map(|&v| program.values[v].stored_as)
            .collect::<Vec<_>>()
    };
    let number = matches!(a.kind, OpKind::Number(_));
    a.target == b.target
        && a.args == b.args
        && (!number || a.layer == b.layer)
        && stored(a) == stored(b)
}

/// Sets where every value lies: a buffer where it was made, a view and what is
/// written in place in the buffer. A tensor the CPU computes lies in DRAM, but
/// for one that is stored right away and one element the CPU keeps itself.
pub fn place_values(program: &mut Program) {
    let whole = program.read_whole();
    let run = program.run_order();
    let mut readers = vec![vec![]; program.values.len()];
    let mut stored = HashSet::new();
    // Values pass from op to op of a dispatch; what it gets around it for the
    // memory it takes is a view as anywhere.
    let mut dispatched = HashSet::new();
    let mut around = HashSet::new();
    for &(_, op) in &run {
        program[op].reads().for_each(|v| readers[v].push(op));
        stored.extend(program[op].written_in_place());
        if let OpKind::Pass(pass) = &program[op].kind {
            match pass.scratch.is_empty() {
                true => dispatched.insert(pass.body),
                false => around.insert(pass.body),
            };
        }
    }
    let mut memory: Vec<Memory> = program.values.iter().map(|value| value.memory).collect();
    let is_number = |program: &Program, v: ValueId| program.values[v].memory == Memory::Number;
    for v in (0..memory.len()).filter(|&v| !is_number(program, v)) {
        memory[v] = match &program.values[v].source {
            Source::Op(_) => Memory::Unplaced,
            Source::Weight { .. } if whole[v] && !stored.contains(&v) => Memory::Unplaced,
            _ => Memory::Dram,
        };
    }
    let returned: HashSet<ValueId> = program.main().results.iter().filter_map(Arg::id).collect();
    for &(body, id) in &run {
        let op = &program[id];
        if dispatched.contains(&body) || around.contains(&body) && !program.is_alias(id) {
            continue;
        }
        let several = op.results.len() > 1;
        for &v in op.results.iter().filter(|&&v| !is_number(program, v)) {
            memory[v] = match (&op.kind, program.lies_in(v)) {
                (OpKind::Buffer { .. }, _) => match op.args.get("space") {
                    Arg::Int(CHIP) => Memory::Chip,
                    _ => Memory::Dram,
                },
                (OpKind::Pass(_) | OpKind::Loop { .. }, _) => Memory::Unplaced,
                (_, Some(source)) => memory[source],
                _ if several && readers[v].is_empty() && !returned.contains(&v) => Memory::Unplaced,
                _ if is_stored(program, &readers, v) => Memory::Unplaced,
                _ if !several
                    && program.is_scalar_work(id)
                    && !is_returned(program, &readers, &returned, v) =>
                {
                    Memory::Unplaced
                }
                _ => Memory::Dram,
            };
        }
    }
    for (value, memory) in program.values.iter_mut().zip(memory) {
        value.memory = memory;
    }
}

/// Whether all that is done with a value is to store it, itself or cast.
fn is_stored(program: &Program, readers: &[Vec<OpId>], value: ValueId) -> bool {
    let stores = |&op: &OpId| match &program[op].kind {
        OpKind::Insert => true,
        kind => {
            let same = program.is_alias(op) || *kind == OpKind::Cast;
            same && is_stored(program, readers, program[op].results[0])
        }
    };
    !readers[value].is_empty() && readers[value].iter().all(stores)
}
/// Whether the program gives a value back, itself or a view of it.
fn is_returned(
    program: &Program,
    readers: &[Vec<OpId>],
    returned: &HashSet<ValueId>,
    value: ValueId,
) -> bool {
    returned.contains(&value)
        || readers[value].iter().any(|&op| {
            program.is_alias(op) && is_returned(program, readers, returned, program[op].results[0])
        })
}

/// The part of a tensor a window shows.
#[derive(Clone, Debug, PartialEq)]
struct Part {
    starts: Vec<Arg>,
    sizes: Vec<i64>,
    steps: Vec<i64>,
    /// The dims of one element it leaves out.
    dropped: Vec<usize>,
}
impl Part {
    fn whole(shape: &[i64]) -> Self {
        Self {
            starts: vec![Arg::Int(0); shape.len()],
            sizes: shape.to_vec(),
            steps: vec![1; shape.len()],
            dropped: vec![],
        }
    }
    /// The elements from `start` on along one dim, whole along the others.
    fn along(dim: usize, start: Arg, shape: &[i64]) -> Self {
        let mut part = Self::whole(shape);
        part.starts[dim] = start;
        part
    }
    fn of(op: &Op) -> Option<Self> {
        let OpKind::Window {
            sizes,
            steps,
            dropped,
        } = &op.kind
        else {
            return None;
        };
        Some(Self {
            starts: op.args.get("offsets").items().to_vec(),
            sizes: sizes.clone(),
            steps: steps.clone(),
            dropped: dropped.clone(),
        })
    }
    fn args(&self, source: ValueId) -> Args {
        Args::positional([
            ("source", Arg::Value(source)),
            ("offsets", Arg::List(self.starts.clone())),
            ("sizes", Arg::ints(&self.sizes)),
            ("strides", Arg::ints(&self.steps)),
        ])
    }
    fn dropped_dims(&self) -> Arg {
        Arg::ints(
            &self
                .dropped
                .iter()
                .map(|&dim| dim as i64)
                .collect::<Vec<_>>(),
        )
    }
    /// The op that shows this part of `source`: its kind and its arguments.
    fn into_window(self, source: ValueId) -> (OpKind, Args) {
        let mut args = self.args(source);
        match self.dropped.is_empty() {
            true => args.push_default("squeeze_dim", self.dropped_dims()),
            false => args.push_named("squeeze_dim", self.dropped_dims()),
        }
        (self.into_kind(), args)
    }
    fn into_kind(self) -> OpKind {
        OpKind::Window {
            sizes: self.sizes,
            steps: self.steps,
            dropped: self.dropped,
        }
    }

    /// This part of a view of `inner`, as one part of what `inner` is a part of.
    ///
    /// # Arguments
    ///
    /// * `inner`: the part the view is one of.
    /// * `extents`: the shape of what `inner` is a part of.
    /// * `view`: the shape of the view.
    ///
    /// Returns the shape to see the outer tensor at, and the part of it. None
    /// when the elements are no one part of it.
    fn within(&self, inner: &Self, extents: &[i64], view: &[i64]) -> Option<(Vec<i64>, Self)> {
        let dims = inner.seen_as(extents, view)?;
        let mut part = Self {
            starts: vec![],
            sizes: vec![],
            steps: vec![],
            dropped: vec![],
        };
        for (place, dim) in dims.iter().enumerate() {
            let (start, size, step, dropped) = match dim.shown {
                None => (dim.start.clone(), dim.size, dim.step, true),
                Some(shown) => (
                    start_within(&dim.start, &self.starts[shown], dim.step)?,
                    self.sizes[shown],
                    dim.step * self.steps[shown],
                    self.dropped.contains(&shown),
                ),
            };
            part.starts.push(start);
            part.sizes.push(size);
            part.steps.push(step);
            if dropped {
                part.dropped.push(place);
            }
        }
        Some((dims.iter().map(|dim| dim.extent).collect(), part))
    }

    /// This part of a tensor of these extents, the tensor's dims joined and cut
    /// so that the part has the shape `view`. None when no shape of the tensor
    /// does that.
    fn seen_as(&self, extents: &[i64], view: &[i64]) -> Option<Vec<SeenDim>> {
        let own = |dim: usize, shown| SeenDim {
            extent: extents[dim],
            start: self.starts[dim].clone(),
            size: self.sizes[dim],
            step: self.steps[dim],
            shown,
        };
        let mut dims = vec![];
        let (mut dim, mut shown) = (0, 0);
        loop {
            if self.dropped.contains(&dim) {
                dims.push(own(dim, None));
                dim += 1;
                continue;
            }
            match (self.sizes.get(dim), view.get(shown)) {
                (None, None) => return Some(dims),
                (Some(a), Some(b)) if a == b => {
                    dims.push(own(dim, Some(shown)));
                    (dim, shown) = (dim + 1, shown + 1);
                }
                (Some(1), _) => {
                    dims.push(own(dim, None));
                    dim += 1;
                }
                (_, Some(1)) => {
                    dims.push(SeenDim::whole(1, shown));
                    shown += 1;
                }
                (Some(_), Some(_)) => {
                    let (dims_end, shown_end) = self.equal_runs(dim, view, shown)?;
                    dims.push(self.joined(
                        extents,
                        dim..dims_end,
                        &view[shown..shown_end],
                        shown,
                    )?);
                    let rest = (shown + 1..shown_end).map(|dim| SeenDim::whole(view[dim], dim));
                    dims.extend(rest);
                    (dim, shown) = (dims_end, shown_end);
                }
                _ => return None,
            }
        }
    }

    /// The ends of the fewest dims of the part from `dim` on and of `view` from
    /// `shown` on that hold as many elements.
    fn equal_runs(&self, dim: usize, view: &[i64], shown: usize) -> Option<(usize, usize)> {
        let (mut own, mut others) = (self.sizes[dim], view[shown]);
        let (mut dim, mut shown) = (dim + 1, shown + 1);
        while own != others {
            if own < others {
                own *= self
                    .sizes
                    .get(dim)
                    .filter(|_| !self.dropped.contains(&dim))?;
                dim += 1;
            } else {
                others *= view.get(shown)?;
                shown += 1;
            }
        }
        Some((dim, shown))
    }

    /// Which dims of the part each run of dims of `view` shows, dim by dim where
    /// they are alike. None when they do not line up.
    fn regrouped(&self, view: &[i64]) -> Option<Vec<(Range<usize>, Range<usize>)>> {
        let mut runs = vec![];
        let (mut dim, mut shown) = (0, 0);
        while let (Some(&own), Some(&other)) = (self.sizes.get(dim), view.get(shown)) {
            let ends = match own == other {
                true => (dim + 1, shown + 1),
                false => self.equal_runs(dim, view, shown)?,
            };
            runs.push((dim..ends.0, shown..ends.1));
            (dim, shown) = ends;
        }
        (dim == self.sizes.len() && shown == view.len()).then_some(runs)
    }

    /// The first dim of `view`, which shows the dims `joined` of the part, over
    /// these dims of the tensor made one. The part must be one run of them that
    /// starts and ends between whole ones of the other dims of `view`.
    fn joined(
        &self,
        extents: &[i64],
        joined: Range<usize>,
        view: &[i64],
        shown: usize,
    ) -> Option<SeenDim> {
        let first = joined.start;
        let whole = |dim: usize| self.starts[dim] == Arg::Int(0) && self.sizes[dim] == extents[dim];
        if joined.clone().any(|dim| self.steps[dim] != 1) || !(first + 1..joined.end).all(whole) {
            return None;
        }
        let Arg::Int(start) = self.starts[first] else {
            return None;
        };
        let inner: i64 = extents[first + 1..joined.end].iter().product();
        let per_step: i64 = view[1..].iter().product();
        let (length, start) = (extents[first] * inner, start * inner);
        if per_step == 0 || length % per_step != 0 || start % per_step != 0 {
            return None;
        }
        Some(SeenDim {
            extent: length / per_step,
            start: Arg::Int(start / per_step),
            size: view[0],
            step: 1,
            shown: Some(shown),
        })
    }
}

/// One dim of a tensor and the part of it that is seen.
struct SeenDim {
    extent: i64,
    start: Arg,
    size: i64,
    step: i64,
    /// The dim of the view that shows it; None when none does.
    shown: Option<usize>,
}
impl SeenDim {
    fn whole(extent: i64, shown: usize) -> Self {
        Self {
            extent,
            start: Arg::Int(0),
            size: extent,
            step: 1,
            shown: Some(shown),
        }
    }
}

/// Where a part starts that begins at `inner` of one that begins at `outer` and
/// takes every `step`th element. None when that takes arithmetic at run time.
fn start_within(outer: &Arg, inner: &Arg, step: i64) -> Option<Arg> {
    match (outer, inner) {
        (Arg::Int(outer), Arg::Int(inner)) => Some(Arg::Int(outer + inner * step)),
        (Arg::Int(0), inner) if step == 1 => Some(inner.clone()),
        (outer, Arg::Int(0)) => Some(outer.clone()),
        _ => None,
    }
}

/// Whether an op gives its first operand with a part of it replaced, and keeps
/// the operand as it is.
fn replaces_part(op: &Op) -> bool {
    matches!(
        op.symbol(),
        "index_put" | "slice_scatter" | "select_scatter"
    )
}

/// A program whose ops change.
struct Editor<'a> {
    program: &'a mut Program,
    /// By op: its body, and its place there.
    at: Vec<(BodyId, usize)>,
    /// By value: every op that reads it, itself or in a body it runs.
    readers: Vec<Vec<OpId>>,
    /// The op that stands for an input or a weight in the program's body: a
    /// buffer may have to be there before one of them.
    given: HashMap<ValueId, OpId>,
    /// By body: the names it has given.
    names: Vec<Names>,
}

impl<'a> Editor<'a> {
    fn new(program: &'a mut Program) -> Self {
        let mut given = HashMap::new();
        let order = program.steps().into_iter().map(|step| match step {
            Step::Op(op) => op,
            Step::Given(v) => {
                let op = Op::new(OpKind::Other, "given", Args::default());
                let op = program.add(op, vec![]);
                program[op].results = vec![v];
                given.insert(v, op);
                op
            }
        });
        let order = order.collect();
        program.main_mut().order = order;
        let mut editor = Self {
            at: vec![(0, 0); program.next_op().index()],
            readers: vec![vec![]; program.values.len()],
            given,
            names: vec![],
            program,
        };
        let bodies = 0..editor.program.bodies.len();
        editor.names = bodies.map(|body| editor.names_in(body)).collect();
        let mut depth = vec![0; editor.program.values.len()];
        editor.read_body(0, &mut vec![], &mut depth);
        editor
    }

    fn names_in(&self, body: BodyId) -> Names {
        let body = &self.program.bodies[body];
        let ops = body.order.iter().map(|&op| &self.program[op]);
        let values = ops.clone().flat_map(|op| op.results.iter());
        let values = body.inputs.iter().chain(values);
        let values = values.map(|&v| &self.value(v).name);
        let (mut names, mut told) = (Names::default(), HashSet::new());
        for name in ops.map(|op| &op.name).chain(values) {
            if told.insert(name) {
                names.take(name);
            }
        }
        names
    }

    /// Numbers ops and values in the order they have now.
    fn finish(self) {
        let given: HashMap<_, _> = self.given.iter().map(|(&v, &op)| (op, v)).collect();
        let step = |op: &OpId| given.get(op).map_or(Step::Op(*op), |&v| Step::Given(v));
        let steps: Vec<_> = self.program.main().order.iter().map(step).collect();
        self.program.renumber(&steps);
    }

    /// Notes where the ops of a body stand and what they read.
    ///
    /// `around` are the ops that run the body, from the program's own on, and
    /// `depth` tells of a value how many run the body that makes it.
    fn read_body(&mut self, body: BodyId, around: &mut Vec<OpId>, depth: &mut [usize]) {
        for &input in &self.program.bodies[body].inputs {
            depth[input] = around.len();
        }
        for (place, op) in self.order(body).into_iter().enumerate() {
            self.at[op.index()] = (body, place);
            around.push(op);
            let mut read: Vec<ValueId> = self.program[op].reads().collect();
            let inner: Vec<BodyId> = self.program[op].bodies().collect();
            for body in inner {
                self.read_body(body, around, depth);
                let results = &self.program.bodies[body].results;
                read.extend(results.iter().filter_map(Arg::id));
            }
            for v in read {
                for &reader in &around[depth[v]..] {
                    if !self.readers[v].contains(&reader) {
                        self.readers[v].push(reader);
                    }
                }
            }
            around.pop();
            for &result in &self.program[op].results {
                depth[result] = around.len();
            }
        }
    }

    fn order(&self, body: BodyId) -> Vec<OpId> {
        self.program.bodies[body].order.clone()
    }
    fn body(&self, op: OpId) -> BodyId {
        self.at[op.index()].0
    }
    fn place(&self, op: OpId) -> usize {
        self.at[op.index()].1
    }
    /// The op of the program's own body that makes a value or stands for it.
    fn stands_at(&self, value: ValueId) -> Option<OpId> {
        let given = self.given.get(&value).copied();
        self.program.maker(value).or(given)
    }
    /// Whether an op reads a value of the program's own body, or the program
    /// gives it back.
    fn is_read(&self, value: ValueId) -> bool {
        let mut given_back = self.program.main().results.iter().filter_map(Arg::id);
        !self.readers[value].is_empty() || given_back.any(|v| v == value)
    }
    fn result(&self, op: OpId) -> ValueId {
        self.program[op].results[0]
    }
    fn value(&self, value: ValueId) -> &Value {
        &self.program.values[value]
    }

    // -------------------------------------------------------- what names what

    /// The op of this body that makes a value.
    fn maker(&self, value: ValueId, body: BodyId) -> Option<OpId> {
        self.program
            .maker(value)
            .filter(|&op| self.body(op) == body)
    }
    /// The ops of a body that read a value.
    fn readers(&self, value: ValueId, body: BodyId) -> impl Iterator<Item = OpId> + '_ {
        let readers = self.readers[value].iter().copied();
        readers.filter(move |&op| self.body(op) == body)
    }
    /// The value a name is made from.
    fn lies_in(&self, name: ValueId, body: BodyId) -> Option<ValueId> {
        self.maker(name, body)?;
        self.program.lies_in(name)
    }
    /// The buffer a value names; None for one an op makes in memory of its own.
    fn buffer(&self, value: ValueId, body: BodyId) -> Option<ValueId> {
        let mut root = value;
        while let Some(source) = self.lies_in(root, body) {
            root = source;
        }
        let is_buffer = |op: OpId| matches!(self.program[op].kind, OpKind::Buffer { .. });
        let maker = self.maker(root, body);
        maker.is_none_or(is_buffer).then_some(root)
    }
    /// The buffer an op writes into through `into`.
    fn written(&self, op: OpId, into: ValueId) -> Result<ValueId, Refusal> {
        self.buffer(into, self.body(op)).ok_or_else(|| {
            let op = &self.program[op];
            Refusal::unbuilt(format!(
                "'{}' ({}) writes '{}', which names no buffer but a value an op computes: the \
                 write would land in a copy",
                op.name,
                op.target,
                self.value(into).name
            ))
        })
    }
    /// The names of the contents a buffer has before `write`, those included
    /// that an op gives which replaces a part of them.
    fn names(&self, buffer: ValueId, body: BodyId, write: Option<OpId>) -> Vec<ValueId> {
        let mut names = vec![buffer];
        let mut next = 0;
        while let Some(&name) = names.get(next) {
            next += 1;
            for op in self.readers(name, body).filter(|&op| Some(op) != write) {
                let Some(&result) = self.program[op].results.first() else {
                    continue;
                };
                let replaced = replaces_part(&self.program[op])
                    && self.program[op].operands().next() == Some(name);
                let is_name = replaced || self.program.lies_in(result) == Some(name);
                if is_name && !names.contains(&result) {
                    names.push(result);
                }
            }
        }
        names
    }
    /// The ops that read these contents, and not only give them a name or
    /// write into them.
    fn reads(&self, names: &[ValueId], body: BodyId, write: Option<OpId>) -> Vec<OpId> {
        let readers = names.iter().flat_map(|&name| self.readers(name, body));
        let reads = |&op: &OpId| {
            let op_is = &self.program[op];
            let names_them = op_is.results.first().is_some_and(|v| names.contains(v));
            Some(op) != write && (!names_them || replaces_part(op_is))
        };
        readers.filter(reads).collect()
    }
    /// Whether these contents are still needed behind a place of the body.
    fn needed_behind(
        &self,
        names: &[ValueId],
        body: BodyId,
        write: Option<OpId>,
        place: usize,
    ) -> bool {
        let results = &self.program.bodies[body].results;
        let given_back = |arg: &Arg| arg.id().is_some_and(|v| names.contains(&v));
        let reads = self.reads(names, body, write);
        reads.into_iter().any(|op| self.place(op) > place) || results.iter().any(given_back)
    }

    // --------------------------------------------------------------- changes

    /// Sets the places of a body's ops from this one on.
    fn count_from(&mut self, body: BodyId, first: usize) {
        for (place, op) in self.program.bodies[body]
            .order
            .iter()
            .enumerate()
            .skip(first)
        {
            self.at[op.index()] = (body, place);
        }
    }
    /// Puts an op at this place of a body, with a result of this shape that is
    /// typed like a value. One without a name is named after what it does.
    fn insert(&mut self, body: BodyId, place: usize, op: Op, made: Option<Value>) -> OpId {
        let read: Vec<_> = op.reads().collect();
        let op = self.program.add(op, made.into_iter().collect());
        self.program.bodies[body].order.insert(place, op);
        self.at.push((body, place));
        self.count_from(body, place);
        self.readers.resize(self.program.values.len(), vec![]);
        self.note(op, read);
        match std::mem::take(&mut self.program[op].name) {
            name if name.is_empty() => self.name_anew(op),
            name => self.name(op, &name),
        }
        op
    }
    fn name_anew(&mut self, op: OpId) {
        self.name(op, &name_of(&self.program[op].target));
    }
    /// Names an op so, with a number behind it when its body has the name. One
    /// that is in no nest is a layer of its own.
    fn name(&mut self, op: OpId, name: &str) {
        let body = self.body(op);
        let name = self.names[body].take(name);
        if let Some(result) = op_result(&self.program[op]) {
            self.program.values[result].name.clone_from(&name);
        }
        let nest = self.program.nest_of(op);
        self.program[op].name = name;
        if nest.is_none() {
            self.make_layer(op);
        }
    }
    /// Makes an op of the program's own body, in no nest, a layer of its own when
    /// it gives a tensor.
    fn make_layer(&mut self, op: OpId) {
        let is_tensor = |v| self.value(v).memory != Memory::Number;
        if self.body(op) != 0 || !op_result(&self.program[op]).is_some_and(is_tensor) {
            return;
        }
        let layer = Layer {
            name: self.program[op].name.clone(),
            main_op: Some(self.program[op].target.clone()),
            ..Layer::default()
        };
        self.program[op].layer = Some(self.program.layers.len());
        self.program.layers.push(layer);
    }
    fn note(&mut self, op: OpId, read: Vec<ValueId>) {
        for v in read {
            if !self.readers[v].contains(&op) {
                self.readers[v].push(op);
            }
        }
    }
    fn forget(&mut self, op: OpId) {
        for v in self.program[op].reads() {
            self.readers[v].retain(|&reader| reader != op);
        }
    }
    fn remove(&mut self, op: OpId) {
        self.forget(op);
        let (body, place) = self.at[op.index()];
        self.program.bodies[body].order.remove(place);
        self.count_from(body, place);
    }
    fn move_to(&mut self, op: OpId, place: usize) {
        let (body, from) = self.at[op.index()];
        let order = &mut self.program.bodies[body].order;
        order.remove(from);
        order.insert(place, op);
        self.count_from(body, from.min(place));
    }
    /// Makes an op another one with the same results.
    fn turn(&mut self, op: OpId, kind: OpKind, target: &str, args: Args) {
        self.forget(op);
        let read = args.values().map(|(_, v)| v).collect();
        let changed = &mut self.program[op];
        (changed.kind, changed.target, changed.args) = (kind, target.to_owned(), args);
        self.note(op, read);
    }
    fn rename_results(&mut self, body: BodyId, new: impl Fn(ValueId) -> ValueId) {
        let results = &mut self.program.bodies[body].results;
        results.iter_mut().for_each(|arg| arg.rename(&new));
    }
    /// Has everything that reads `old` read `new`.
    fn read_instead(&mut self, old: ValueId, new: ValueId) {
        let readers = std::mem::take(&mut self.readers[old]);
        let rename = |v: ValueId| if v == old { new } else { v };
        let body = self.program.maker(old).map_or(0, |op| self.body(op));
        let mut returned = vec![body];
        for &op in &readers {
            self.program[op].rename(rename);
            returned.extend(self.program[op].bodies());
        }
        for body in returned {
            self.rename_results(body, rename);
        }
        for op in readers {
            self.note(op, vec![new]);
        }
    }

    /// A value of this shape with the dtypes of another one.
    fn like(&self, value: ValueId, shape: Vec<i64>) -> Value {
        Value {
            shape,
            name: String::new(),
            ..self.value(value).clone()
        }
    }
    /// The elements of a buffer in another shape.
    fn view(source: ValueId, shape: &[i64]) -> (OpKind, &'static str, Args) {
        let args = [("self", Arg::Value(source)), ("shape", Arg::ints(shape))];
        (OpKind::View, "aten.reshape.default", Args::positional(args))
    }
    /// Has the CPU copy a value into a buffer or a window, at this place.
    fn copy_into(&mut self, value: ValueId, window: ValueId, body: BodyId, place: usize) {
        let clone = Op::new(
            OpKind::Host { computes: false },
            "aten.clone.default",
            Args::positional([("self", Arg::Value(value))]),
        );
        let made = self.like(value, self.program.shape(value).to_vec());
        let clone = self.insert(body, place, clone, Some(made));
        let args = [
            ("src", Arg::Value(self.result(clone))),
            ("dst", Arg::Value(window)),
        ];
        let store = Op::new(
            OpKind::Insert,
            "voyager.insert.default",
            Args::positional(args),
        );
        self.insert(body, place + 1, store, None);
    }

    // ------------------------------------------------- one buffer for several

    /// Has both sides of a branch write each tensor they make for its result
    /// into one buffer ahead of the branch: the nest that makes it, else the CPU.
    /// A result that is on one side what a value around the branch holds is left
    /// for `store_in_branch`.
    fn keep_results(&mut self, branch: OpId, sides: [BodyId; 2]) {
        for (i, result) in self.program[branch].results.clone().into_iter().enumerate() {
            if !self.is_read(result) {
                continue;
            }
            let made = sides.map(|side| {
                let made = self.program.bodies[side].results[i].id()?;
                let first = *self.versions(made, side).last()?;
                self.maker(first, side).map(|_| made)
            });
            let [Some(yes), Some(no)] = made else {
                continue;
            };
            let made = [yes, no];
            let own = made.map(|v| {
                let op = self.program.maker(v)?;
                matches!(self.program[op].kind, OpKind::Buffer { .. }).then_some(op)
            });
            let (buffer, holds) = match own.iter().flatten().next() {
                Some(&op) => (self.program[op].clone(), self.result(op)),
                None => {
                    let value = self.value(yes);
                    let mut args = Args::positional([
                        ("size", Arg::ints(&value.shape)),
                        ("dtype", Arg::Dtype(value.computed_as)),
                    ]);
                    args.push_default("space", Arg::Int(DRAM));
                    args.push_default("num_slots", Arg::Int(0));
                    (Op::new(BUFFER, BUFFER_OP, args), yes)
                }
            };
            let holds = self.like(holds, self.program.shape(holds).to_vec());
            let buffer = self.insert(0, self.place(branch), buffer, Some(holds));
            let buffer = self.result(buffer);
            for ((side, made), own) in sides.into_iter().zip(made).zip(own) {
                if let Some(own) = own {
                    self.read_instead(made, buffer);
                    self.remove(own);
                    continue;
                }
                let end = self.program.bodies[side].order.len();
                self.copy_into(made, buffer, side, end);
                self.rename_results(side, |v| if v == made { buffer } else { v });
            }
            self.note(branch, vec![buffer]);
            self.read_instead(result, buffer);
        }
    }

    // ------------------------------------------------------- writes of a part

    fn may_write(&self, value: ValueId, body: BodyId, kept: &HashSet<ValueId>) -> bool {
        let buffer = self.buffer(value, body);
        buffer.is_some_and(|v| kept.contains(&v) || self.maker(v, body).is_some())
    }

    /// Has both sides of a branch write in place when each result is, on both,
    /// the contents of one value around the branch, changed or not. The branch
    /// then gives nothing.
    fn store_in_branch(
        &mut self,
        branch: OpId,
        sides: [BodyId; 2],
        kept: &HashSet<ValueId>,
    ) -> Result<(), Refusal> {
        let [yes, no] = sides.map(|side| {
            let results = self.program.bodies[side].results.iter();
            let changed = results.map(|result| self.versions(result.id()?, side).pop());
            let outer = |v: &ValueId| self.maker(*v, side).is_none();
            changed.map(|v| v.filter(outer)).collect::<Option<Vec<_>>>()
        });
        let Some(written) = yes.filter(|yes| !yes.is_empty() && no.as_ref() == Some(yes)) else {
            return Ok(());
        };
        if !written.iter().all(|&v| self.may_write(v, 0, kept)) {
            return Ok(());
        }
        for side in sides {
            // A copy of what is written in place is what is written.
            for i in 0..written.len() {
                let Some(result) = self.program.bodies[side].results[i].id() else {
                    continue;
                };
                for v in self.versions(result, side) {
                    let Some(op) = self.maker(v, side) else {
                        continue;
                    };
                    let copied = self.program.source(op);
                    if let ("clone", Some(source)) = (self.program[op].symbol(), copied) {
                        self.read_instead(v, source);
                        self.remove(op);
                    }
                }
            }
            self.store_parts(side, &written.iter().copied().collect());
            let results = std::mem::take(&mut self.program.bodies[side].results);
            for (result, &into) in results.iter().filter_map(Arg::id).zip(&written) {
                if self.buffer(result, side) != Some(into) {
                    return Err(Refusal::unbuilt(format!(
                        "{}: a branch reads the old contents of {} after {} writes it, so the \
                         write is not stored in place",
                        self.program[branch].name,
                        self.value(into).name,
                        self.value(result).name
                    )));
                }
            }
        }
        // One of the model is no layer when it gives nothing. A cache's fold,
        // which has no main op, stays one.
        let layer = self.program[branch].layer;
        self.program[branch].layer = layer.filter(|&layer| {
            let layer = &self.program.layers[layer];
            layer.group.is_some() || layer.main_op.is_none()
        });
        let results = std::mem::take(&mut self.program[branch].results);
        for (result, into) in results.into_iter().zip(written) {
            self.read_instead(result, into);
        }
        Ok(())
    }

    /// A value, then each one it is a copy of or was made from by replacing a
    /// part.
    fn versions(&self, value: ValueId, body: BodyId) -> Vec<ValueId> {
        let earlier = |&v: &ValueId| {
            let op = self.maker(v, body)?;
            let changes = replaces_part(&self.program[op]) || self.program[op].symbol() == "clone";
            self.program.source(op).filter(|_| changes)
        };
        std::iter::successors(Some(value), earlier).collect()
    }

    /// Has each op of a body that replaces a part of a buffer's contents write
    /// it in place, first to last. A copy of a buffer into itself, which that
    /// leaves, goes.
    fn store_parts(&mut self, body: BodyId, kept: &HashSet<ValueId>) {
        for op in self.order(body) {
            let op_is = &self.program[op];
            match op_is.symbol() {
                "empty" | "empty_like" => {
                    let value = self.value(self.result(op));
                    let args = buffer_args(&value.shape, value.computed_as);
                    self.turn(op, BUFFER, BUFFER_OP, args);
                    self.make_layer(op);
                }
                "copy_" => {
                    let names: Vec<_> = op_is.operands().collect();
                    let &[into, from] = &names[..] else {
                        continue;
                    };
                    let buffer = self.buffer(into, body);
                    if buffer.is_some() && buffer == self.buffer(from, body) {
                        self.read_instead(self.result(op), into);
                        self.remove(op);
                    }
                }
                _ if replaces_part(op_is) => self.store_part(op, body, kept),
                _ => {}
            }
        }
    }

    fn store_part(&mut self, op: OpId, body: BodyId, kept: &HashSet<ValueId>) {
        let Some(base) = self.program.source(op) else {
            return;
        };
        let place = self.place(op);
        let Some(buffer) = self
            .buffer(base, body)
            .filter(|_| self.may_write(base, body, kept))
        else {
            return;
        };
        let names = self.names(buffer, body, Some(op));
        if self.needed_behind(&names, body, Some(op), place) {
            return;
        }
        let mut args = self.program[op].args.clone();
        if self.program[op].symbol() == "index_put" {
            let host = OpKind::Host { computes: false };
            self.turn(op, host, "aten.index_put_.default", args);
            return self.name_anew(op);
        }
        let Some(part) = args.get("src").id() else {
            return;
        };
        let target = match self.program[op].symbol() {
            "slice_scatter" => SLICE,
            _ => SELECT,
        };
        let host = OpKind::Host { computes: false };
        args.remove("src");
        let view = Op::new(host.clone(), target, args);
        let made = self.like(base, self.program.shape(part).to_vec());
        let view = self.insert(body, place, view, Some(made));
        let into = Arg::Value(self.result(view));
        let mut args = Args::positional([("self", into), ("src", Arg::Value(part))]);
        args.push_default("non_blocking", Arg::Bool(false));
        self.turn(op, host, COPY, args);
        self.name_anew(op);
        // It gives the whole buffer, not only the part it writes.
        self.read_instead(self.result(op), base);
    }

    // ---------------------------------------------------------------- windows

    /// Whether a part a CPU op takes of `source` is read behind a write into the
    /// buffer: as a window it would show what was written.
    fn read_past_write(&self, op: OpId, source: ValueId) -> bool {
        let Some(buffer) = self.buffer(source, 0) else {
            return false;
        };
        let place = self.place(op);
        let written = self.names(buffer, 0, None).into_iter().flat_map(|name| {
            self.readers(name, 0).filter(move |&op| {
                let op = &self.program[op];
                // A branch of the model may write what it takes.
                op.written_in_place() == Some(name) || matches!(op.kind, OpKind::Branch { .. })
            })
        });
        let first = written
            .map(|op| self.place(op))
            .filter(|&at| at > place)
            .min();
        first.is_some_and(|first| {
            let names = self.names(self.result(op), 0, None);
            self.needed_behind(&names, 0, None, first)
        })
    }

    /// One index of a dim, when all dims in front have one element: a run of
    /// the source.
    fn select(&mut self, op: OpId, dim: usize) {
        let args = &self.program[op].args;
        let (Some(source), Some(index)) = (args.get("self").id(), args.get("index").int()) else {
            return;
        };
        let shape = self.program.shape(source);
        if !shape[..dim].iter().all(|&n| n == 1) || self.read_past_write(op, source) {
            return;
        }
        let index = if index < 0 { index + shape[dim] } else { index };
        let mut part = Part::along(dim, Arg::Int(index), shape);
        part.sizes[dim] = 1;
        part.dropped = vec![dim];
        self.show(op, source, part);
    }

    fn slice(&mut self, op: OpId, dim: usize, start: i64, step: i64) {
        let args = &self.program[op].args;
        let Some(source) = args.get("self").id() else {
            return;
        };
        let result = self.result(op);
        let readers = &self.readers[result];
        // A store writes each element where the window has it, at any step; a
        // reader needs them next to each other.
        let only_written = !readers.is_empty()
            && (readers.iter()).all(|&op| self.program[op].written_in_place() == Some(result));
        if args.get("end").id().is_some()
            || !(step == 1 || only_written)
            || self.read_past_write(op, source)
        {
            return;
        }
        let mut part = Part::along(dim, Arg::Int(start), self.program.shape(result));
        part.steps[dim] = step;
        self.show(op, source, part);
    }

    /// Makes an op a window that shows a part of `source`; leaves it as it is
    /// when the part is no one window of the buffer.
    fn show(&mut self, op: OpId, source: ValueId, part: Part) {
        if self.window_under(source, 0).is_some() {
            if !self.restate(op, source, &part) {
                return;
            }
        } else {
            let (kind, args) = part.into_window(source);
            self.turn(op, kind, WINDOW_OP, args);
            let (result, stored_as) = (self.result(op), self.value(source).stored_as);
            self.program.values[result].stored_as = stored_as;
        }
        self.name_anew(op);
    }

    /// The window a value is, or a view of.
    fn window_under(&self, value: ValueId, body: BodyId) -> Option<OpId> {
        let mut op = self.maker(value, body)?;
        while self.program.is_alias(op) && self.program[op].kind != OpKind::AsStrided {
            op = self.maker(self.program.source(op)?, body)?;
        }
        matches!(self.program[op].kind, OpKind::Window { .. }).then_some(op)
    }

    /// Makes an op the window of a buffer that shows a part of `view`, which is
    /// a window of the buffer or a view of one. Returns whether one window can.
    fn restate(&mut self, op: OpId, view: ValueId, part: &Part) -> bool {
        let body = self.body(op);
        let Some(inner) = self.window_under(view, body) else {
            return false;
        };
        let (Some(under), Some(buffer)) =
            (Part::of(&self.program[inner]), self.program.source(inner))
        else {
            return false;
        };
        let extents = self.program.shape(buffer).to_vec();
        let Some((shape, part)) = part.within(&under, &extents, self.program.shape(view)) else {
            return false;
        };
        let mut source = buffer;
        if shape != extents {
            let (kind, target, args) = Self::view(buffer, &shape);
            let made = self.like(buffer, shape);
            let seen = Op::new(kind, target, args);
            let seen = self.insert(body, self.place(op), seen, Some(made));
            source = self.result(seen);
        }
        let mut args = part.args(source);
        args.push("squeeze_dim", part.dropped_dims());
        self.turn(op, part.into_kind(), WINDOW_OP, args);
        // The first that says how its elements are stored.
        let result = self.result(op);
        let told = [result, self.result(inner), buffer].map(|v| self.value(v));
        let told = told.iter().find(|v| v.stored_as != v.computed_as);
        if let Some(stored) = told.map(|v| v.stored_as) {
            self.program.values[result].stored_as = stored;
        }
        true
    }

    /// Removes a window or view that nothing reads any more, and those it was
    /// made from.
    fn remove_unread(&mut self, mut name: ValueId) {
        while self.readers[name].is_empty() {
            let Some((op, source)) = self.program.maker(name).zip(self.program.lies_in(name))
            else {
                return;
            };
            self.remove(op);
            name = source;
        }
    }

    /// Has a window of a body name its buffer, where it names another window or
    /// a view of one; and a loop, branch or group of ops that reads a view of a
    /// window read a window.
    fn restate_windows(&mut self, body: BodyId) -> Result<(), Refusal> {
        for op in self.order(body) {
            let Some(source) = self.program.source(op) else {
                continue;
            };
            if let Some(part) = Part::of(&self.program[op]) {
                let Some(window) = self.window_under(source, body) else {
                    continue;
                };
                if !self.restate(op, source, &part) {
                    return Err(Refusal::unbuilt(format!(
                        "'{}' windows {}, a view of the window '{}', in a region no one window of \
                         its buffer names",
                        self.program[op].name,
                        self.value(source).name,
                        self.program[window].name
                    )));
                }
                self.remove_unread(source);
            } else if self.program.is_alias(op) && self.window_under(source, body).is_some() {
                self.window_for_regions(op);
            }
        }
        Ok(())
    }

    fn window_for_regions(&mut self, view: OpId) {
        let (body, shown) = (self.body(view), self.result(view));
        let runs_ops = |op: &OpId| match &self.program[*op].kind {
            OpKind::Loop { .. } | OpKind::Branch { .. } => true,
            OpKind::Pass(pass) => pass.scratch.is_empty() && self.program.is_group(pass),
            _ => false,
        };
        let regions: Vec<_> = self.readers(shown, body).filter(runs_ops).collect();
        if regions.is_empty() {
            return;
        }
        let part = Part::whole(self.program.shape(shown));
        let made = self.like(shown, part.sizes.clone());
        let window = window_op(part.clone(), shown);
        let window = self.insert(body, self.place(view) + 1, window, Some(made));
        let result = self.result(window);
        for &region in &regions {
            self.read_instead_in(region, shown, result);
        }
        if self.restate(window, shown, &part) {
            self.remove_unread(shown);
        } else {
            self.read_instead(result, shown);
            self.remove(window);
        }
    }
    /// Has an op and the bodies it runs read `new` where they read `old`.
    fn read_instead_in(&mut self, op: OpId, old: ValueId, new: ValueId) {
        let rename = |v: ValueId| if v == old { new } else { v };
        self.program[op].rename(rename);
        self.readers[old].retain(|&reader| reader != op);
        self.note(op, vec![new]);
        let inner: Vec<_> = self.program[op].bodies().collect();
        for body in inner {
            self.rename_results(body, rename);
            for op in self.order(body) {
                if self.readers[old].contains(&op) {
                    self.read_instead_in(op, old, new);
                }
            }
        }
    }

    // ------------------------------------------------- results where they stay

    /// The buffer of a nest that a value is all of.
    fn nest_buffer(&self, value: ValueId, body: BodyId) -> Option<OpId> {
        let mut value = value;
        loop {
            let op = self.maker(value, body)?;
            if matches!(self.program[op].kind, OpKind::Buffer { .. }) {
                return Some(op);
            }
            let source = self.program.source(op)?;
            let all = matches!(self.program[op].kind, OpKind::Window { .. })
                && self.value(op_result(&self.program[op])?).elements()
                    == self.value(source).elements();
            if !all && !self.program.is_alias(op) {
                return None;
            }
            value = source;
        }
    }
    fn first_reader(&self, buffer: OpId) -> Option<OpId> {
        let readers = self.readers(self.result(buffer), self.body(buffer));
        readers.min_by_key(|&op| self.place(op))
    }
    /// Has a nest store into a window what it stored into a buffer of its own:
    /// through a view of the window, put at this place, when the shapes differ.
    /// Returns whether they do.
    fn redirect(&mut self, buffer: OpId, window: ValueId, place: usize) -> bool {
        let old = self.result(buffer);
        let shape = self.program.shape(old).to_vec();
        let reshaped = shape != self.program.shape(window);
        let mut into = window;
        if reshaped {
            let (kind, target, args) = Self::view(window, &shape);
            let made = self.like(window, shape);
            let mut view = Op::new(kind, target, args);
            // A nest is synchronized as one run of ops.
            view.layer = self.program.nest_of(buffer);
            let view = self.insert(self.body(buffer), place, view, Some(made));
            into = self.result(view);
        }
        self.read_instead(old, into);
        self.remove(buffer);
        reshaped
    }

    /// Whether a buffer of a nest can be this part of a cat of these extents:
    /// each view of it then has to be one window of the cat, and each view of a
    /// slice of it must keep the dims of the slice, but for those of one
    /// element. What is written into it behind the cat would change the cat too.
    fn can_be_part(&self, buffer: OpId, cat: OpId, extents: &[i64], part: &Part) -> bool {
        let long_dims = |v: ValueId| {
            let shape = self.program.shape(v).iter();
            shape.copied().filter(|&n| n > 1).collect::<Vec<_>>()
        };
        let all = self.value(self.result(buffer)).elements();
        let mut names = vec![self.result(buffer)];
        while let Some(name) = names.pop() {
            let view = self.maker(name, 0).filter(|&op| self.program.is_alias(op));
            let source = view.and_then(|op| self.program.source(op));
            let fits = if self.value(name).elements() == all {
                part.seen_as(extents, self.program.shape(name)).is_some()
            } else {
                source.is_none_or(|source| long_dims(name) == long_dims(source))
            };
            if !fits {
                return false;
            }
            for op in self.readers(name, 0) {
                let op_is = &self.program[op];
                if op_is.written_in_place() == Some(name) && self.place(op) > self.place(cat) {
                    return false;
                }
                let slices = op_is.target == SLICE && self.program.source(op) == Some(name);
                let results = op_is.results.iter().copied();
                names.extend(results.filter(|&v| slices || self.program.lies_in(v) == Some(name)));
            }
        }
        true
    }

    /// Gives a buffer the shape of the view of it, the one reader it has, and
    /// has its nest view each tile so. None when something else reads the buffer,
    /// or a tile is no whole number of rows of the dims that the view regroups.
    fn store_as_viewed(&mut self, view: ValueId) -> Option<()> {
        let viewer = self.maker(view, 0)?;
        let whole = self.program.source(viewer)?;
        let buffer = self.maker(whole, 0)?;
        let kinds = (&self.program[viewer].kind, &self.program[buffer].kind);
        let (OpKind::View, OpKind::Buffer { .. }) = kinds else {
            return None;
        };
        let regrouped =
            Part::whole(self.program.shape(whole)).regrouped(self.program.shape(view))?;
        let mut stores = vec![];
        for &op in self.readers[whole].iter().filter(|&&op| op != viewer) {
            let op_is = &self.program[op];
            if op_is.bodies().next().is_some() {
                continue;
            }
            let into = op_is.args.get("dst").id();
            let moved = *op_is.args.get("permutation") != Arg::None;
            if !matches!(op_is.kind, OpKind::Store(_)) || into != Some(whole) || moved {
                return None;
            }
            let tile = op_is.args.get("src").id()?;
            let (mut starts, mut sizes) = (vec![], vec![]);
            for (dims, shown) in &regrouped {
                let start = &op_is.args.get("offsets").items()[dims.clone()];
                let size = &self.program.shape(tile)[dims.clone()];
                // Only the first dim of a run may be cut.
                let inner = &self.program.shape(whole)[dims.start + 1..dims.end];
                let rows = &self.program.shape(view)[shown.start + 1..shown.end];
                let (held, row) = (inner.iter().product::<i64>(), rows.iter().product::<i64>());
                let cut = start[1..].iter().any(|start| *start != Arg::Int(0));
                if cut || size[1..] != *inner || size[0] * held % row != 0 {
                    return None;
                }
                starts.push(match start[0] {
                    Arg::Int(first) if first * held % row == 0 => (Arg::Int(first * held / row), 1),
                    Arg::Value(_) if held % row == 0 => (start[0].clone(), held / row),
                    _ => return None,
                });
                starts.extend(rows.iter().map(|_| (Arg::Int(0), 1)));
                sizes.push(size[0] * held / row);
                sizes.extend_from_slice(rows);
            }
            stores.push((op, tile, starts, sizes));
        }
        for (store, tile, starts, sizes) in stores {
            let (kind, target, args) = Self::view(tile, &sizes);
            let seen = self.like(tile, sizes);
            let op = Op::new(kind, target, args);
            let op = self.insert(self.body(store), self.place(store), op, Some(seen));
            let seen = self.result(op);
            let scaled = |(start, times): (Arg, i64)| match start.id().filter(|_| times != 1) {
                Some(first) => {
                    let how = Arithmetic::Mul;
                    let args = [("input", start), ("other", Arg::Int(times))];
                    let args = Args::positional(args);
                    let op = Op::new(OpKind::Number(how), how.function(), args);
                    let made = self.like(first, vec![]);
                    let op = self.insert(self.body(store), self.place(store), op, Some(made));
                    Arg::Value(self.result(op))
                }
                None => start,
            };
            let starts = starts.into_iter().map(scaled).collect();
            self.forget(store);
            let args = &mut self.program[store].args;
            args.set("src", Arg::Value(seen));
            args.set("offsets", Arg::List(starts));
            let read = self.program[store].reads().collect();
            self.note(store, read);
        }
        let shape = self.program.shape(view).to_vec();
        self.program[buffer].args.set("size", Arg::ints(&shape));
        self.program.values[whole].shape = shape;
        self.read_instead(view, whole);
        self.remove(viewer);
        Some(())
    }

    /// Makes a cat a buffer its pieces are written into: by the nest that makes
    /// a piece, else by the CPU. One of which no nest makes a piece stays an op
    /// of the CPU, which reads a tensor joined with itself once, unless it is
    /// copied into a buffer none of them lies in: they then go there themselves.
    fn join(&mut self, cat: OpId, dim: usize) {
        let result = self.result(cat);
        let pieces: Vec<_> = self.program.pieces(cat, dim).collect();
        let whole = self.value(result).clone();
        let Some(&(first, _)) = pieces.first() else {
            return;
        };
        let stored_as = self.value(first).stored_as;
        let alike = |&(v, _): &(ValueId, i64)| {
            let piece = self.value(v);
            piece.shape.len() == whole.shape.len()
                && piece.computed_as == whole.computed_as
                && piece.stored_as == stored_as
        };
        if !pieces.iter().all(alike) {
            return;
        }
        let part = |(v, start)| Part::along(dim, Arg::Int(start), self.program.shape(v));
        let parts: Vec<Part> = pieces.iter().copied().map(part).collect();
        let mut buffers = vec![];
        for (&(v, _), part) in pieces.iter().zip(&parts) {
            // One buffer cannot be in two places.
            let buffer = self.nest_buffer(v, 0);
            let buffer = buffer.filter(|&op| !buffers.contains(&Some(op)));
            let buffer = buffer.filter(|&op| {
                let fits = |editor: &Self| editor.can_be_part(op, cat, &whole.shape, part);
                fits(self) || self.store_as_viewed(v).is_some() && fits(self)
            });
            buffers.push(buffer);
        }
        let moves_on = self.readers(result, 0).any(|op| {
            let op = &self.program[op];
            let is_copy = op.symbol() == "copy_" && op.args.get("src").id() == Some(result);
            let into = op.args.get("self").id().filter(|_| is_copy);
            into.and_then(|into| self.buffer(into, 0))
                .is_some_and(|root| pieces.iter().all(|&(v, _)| self.buffer(v, 0) != Some(root)))
        });
        if buffers.iter().all(Option::is_none) && !moves_on {
            return;
        }
        let anchors = pieces.iter().zip(&buffers);
        let first = anchors.filter_map(|(&(v, _), buffer)| buffer.or_else(|| self.stands_at(v)));
        let Some(first) = first.min_by_key(|&op| self.place(op)) else {
            return;
        };
        let mut place = self.place(first);
        let mut buffer = Op::new(
            BUFFER,
            BUFFER_OP,
            buffer_args(&whole.shape, whole.computed_as),
        );
        buffer.layer = self.program.nest_of(first);
        let mut made = self.like(result, whole.shape.clone());
        made.stored_as = stored_as;
        let buffer = self.insert(0, place, buffer, Some(made));
        let all = self.result(buffer);
        for (i, (part, buffer)) in parts.into_iter().zip(buffers).enumerate() {
            place += 1;
            let made = self.like(all, part.sizes.clone());
            let window = window_op(part, all);
            let window = self.insert(0, place, window, Some(made));
            let window = self.result(window);
            match buffer {
                Some(buffer) => place += usize::from(self.redirect(buffer, window, place + 1)),
                None => {
                    // The nest of an earlier piece may have a new name for it.
                    let piece = self.program[cat].operands().nth(i);
                    piece
                        .into_iter()
                        .for_each(|v| self.copy_into(v, window, 0, self.place(cat)));
                }
            }
        }
        self.read_instead(result, all);
        self.remove(cat);
    }

    /// Has the nest that makes what a copy writes into `into` store it there.
    fn keep_copy(&mut self, copy: OpId) -> Result<(), Refusal> {
        let args = &self.program[copy].args;
        let (Some(into), Some(value)) = (args.get("self").id(), args.get("src").id()) else {
            return Ok(());
        };
        let root = self.written(copy, into)?;
        let Some(buffer) = self.nest_buffer(value, 0) else {
            return Ok(());
        };
        let Some(first) = self.first_reader(buffer) else {
            return Ok(());
        };
        let (kept, made) = (self.value(into), self.value(value));
        if self.on_chip(self.result(buffer)) != self.on_chip(root)
            || kept.shape != made.shape
            || kept.computed_as != made.computed_as
            || !(self.is_window(into) || self.is_dense(into))
            || self.used_between(root, first, copy, |name, op| {
                (op_result(op).and_then(|v| self.program.lies_in(v)) == Some(name)
                    && op.written_in_place() != Some(name))
                    || self.apart(name, into, root)
            })
        {
            return Ok(());
        }
        // The nest must find the names that lead to the window.
        let names = std::iter::successors(Some(into), |&name| self.lies_in(name, 0));
        let mut names: Vec<ValueId> = names.collect();
        names.reverse();
        let place = self.place(first);
        let late = names.iter().filter_map(|&v| self.stands_at(v));
        let late: Vec<OpId> = late.filter(|&op| self.place(op) > place).collect();
        let is_late = |v: ValueId| self.stands_at(v).is_some_and(|op| self.place(op) > place);
        let stuck = |&op: &OpId| {
            let op = &self.program[op];
            let mut operands = op.operands().filter(|v| !names.contains(v));
            op.written_in_place().is_some() || operands.any(is_late)
        };
        if late.iter().any(stuck) {
            return Ok(());
        }
        let layer = self.program.nest_of(first);
        for op in late {
            self.move_to(op, self.place(first));
            self.program[op].layer = layer.or(self.program[op].layer);
        }
        self.redirect(buffer, into, self.place(first));
        self.read_instead(self.result(copy), into);
        self.remove(copy);
        self.remove_unread(value);
        Ok(())
    }

    /// Whether an op between a nest's first use of its buffer and a write uses
    /// the contents of `root`, but for uses that are `harmless`.
    fn used_between(
        &self,
        root: ValueId,
        first: OpId,
        write: OpId,
        harmless: impl Fn(ValueId, &Op) -> bool,
    ) -> bool {
        let body = self.body(write);
        let between = self.place(first) + 1..self.place(write);
        self.names(root, body, Some(write)).into_iter().any(|name| {
            let mut readers = self.readers(name, body);
            readers
                .any(|op| between.contains(&self.place(op)) && !harmless(name, &self.program[op]))
        })
    }

    fn is_window(&self, value: ValueId) -> bool {
        let maker = self.program.maker(value).map(|op| &self.program[op].kind);
        matches!(maker, Some(OpKind::Window { .. }))
    }
    /// Whether the elements of a name lie one behind the other.
    fn is_dense(&self, name: ValueId) -> bool {
        self.program.view(name).is_ok_and(|view| {
            let mut next = 1;
            let shape = self.program.shape(name).iter().rev();
            shape.zip(view.strides.iter().rev()).all(|(&n, &stride)| {
                let dense = n == 1 || stride == next;
                next *= n;
                dense
            })
        })
    }
    fn on_chip(&self, buffer: ValueId) -> bool {
        let maker = self.program.maker(buffer);
        maker.is_some_and(|op| self.program[op].args.get("space").int() == Some(CHIP))
    }

    /// Whether two names of a buffer are windows of it without a common element.
    fn apart(&self, one: ValueId, other: ValueId, root: ValueId) -> bool {
        let part = |mut name: ValueId| {
            let mut op = self.maker(name, 0)?;
            while self.program.is_alias(op) {
                name = self.program.source(op)?;
                op = self.maker(name, 0)?;
            }
            let part = Part::of(&self.program[op])?;
            let starts = part.starts.iter().map(|start| match start {
                Arg::Int(start) => Some(*start),
                _ => None,
            });
            let starts = starts.collect::<Option<Vec<_>>>()?;
            let direct = self.program.source(op) == Some(root);
            (direct && part.steps.iter().all(|&step| step == 1)).then_some((starts, part.sizes))
        };
        let (Some((a, a_sizes)), Some((b, b_sizes))) = (part(one), part(other)) else {
            return false;
        };
        let runs = a.iter().zip(a_sizes).zip(b.iter().zip(b_sizes));
        runs.into_iter()
            .any(|((a, n), (b, m))| a + n <= *b || b + m <= *a)
    }

    // ------------------------------------------------------- rows of a cache

    /// Has the rows an op writes at consecutive positions written into the
    /// window of the cache there.
    fn keep_rows(&mut self, write: OpId) -> Result<(), Refusal> {
        let args = &self.program[write].args;
        let named = args.get("indices").items().iter().enumerate();
        let mut named = named.filter_map(|(dim, index)| Some((dim, index.id()?)));
        let (Some((dim, index)), None) = (named.next(), named.next()) else {
            return Ok(());
        };
        let (Some(into), Some(value)) = (args.get("self").id(), args.get("values").id()) else {
            return Ok(());
        };
        if args.get("accumulate").int() == Some(1) {
            return Ok(());
        }
        let root = self.written(write, into)?;
        let (kept, made) = (self.value(into), self.value(value));
        let other_dims = |(d, (a, b)): (usize, (&i64, &i64))| d == dim || a == b;
        if kept.shape.len() != made.shape.len()
            || !kept
                .shape
                .iter()
                .zip(&made.shape)
                .enumerate()
                .all(other_dims)
        {
            return Ok(());
        }
        let body = self.body(write);
        let start = self.first_position(index, made.shape[dim], body);
        let Some(start) = start.filter(|start| self.computable(start, body)) else {
            return Ok(());
        };
        // A nest stores it when nothing uses the cache in the meantime.
        let buffer = self.nest_buffer(value, body).filter(|&buffer| {
            let own = self.value(self.result(buffer));
            self.on_chip(self.result(buffer)) == self.on_chip(root)
                && own.shape == made.shape
                && made.computed_as == kept.computed_as
        });
        let nest = buffer.zip(buffer.and_then(|buffer| self.first_reader(buffer)));
        let nest = nest.filter(|&(_, first)| !self.used_between(root, first, write, |_, _| false));
        let before = nest.map_or(write, |(_, first)| first);
        let layer = self.program.nest_of(before);
        let start = self.compute_again(&start, before, layer, &mut HashMap::new());
        if let Some(&weight) = self.given.get(&into).filter(|_| body == 0) {
            if self.place(weight) > self.place(before) {
                let inputs = &self.program.main().inputs;
                let is_input = |op: &OpId| inputs.contains(&self.program[*op].results[0]);
                let order = self.program.main().order.iter();
                let top = order.take_while(|op| is_input(op)).count();
                self.move_to(weight, top);
            }
        }
        let part = Part::along(dim, start, self.program.shape(value));
        let made = self.like(into, part.sizes.clone());
        let mut window = window_op(part, into);
        window.layer = layer;
        let window = self.insert(body, self.place(before), window, Some(made));
        let window = self.result(window);
        match nest {
            Some((buffer, first)) => {
                self.redirect(buffer, window, self.place(first));
            }
            None => self.copy_into(value, window, body, self.place(write)),
        }
        self.read_instead(self.result(write), into);
        self.remove(write);
        if nest.is_some() {
            self.remove_unread(value);
        }
        Ok(())
    }

    /// The first of `length` consecutive positions an index holds, as the op
    /// that makes it says; never told by its contents.
    fn first_position(&self, index: ValueId, length: i64, body: BodyId) -> Option<Arg> {
        let value = self.value(index);
        let first = match (&value.source, self.maker(index, body)) {
            (Source::Weight { counts_from, .. }, _) => counts_from
                .filter(|_| value.elements() == length)
                .map(Arg::Int),
            (_, Some(op)) => {
                let op = &self.program[op];
                let step = op.args.get("step").int().unwrap_or(1);
                match op.symbol() {
                    "arange" if step == 1 && value.elements() == length => {
                        Some(op.args.get("start").clone())
                    }
                    "full" if length == 1 => Some(op.args.get("fill_value").clone()),
                    _ => None,
                }
            }
            _ => None,
        };
        // One that counts from the end is no address.
        first.filter(|first| match first {
            Arg::Int(first) => *first >= 0,
            Arg::Value(_) => true,
            _ => false,
        })
    }

    /// Whether a nest can compute a number itself: from numbers its body is
    /// given, and no element of a tensor.
    fn computable(&self, number: &Arg, body: BodyId) -> bool {
        let Arg::Value(v) = number else {
            return true;
        };
        if self.value(*v).memory != Memory::Number {
            return false;
        }
        let Some(op) = self.maker(*v, body) else {
            return true;
        };
        self.program[op]
            .operands()
            .all(|v| self.computable(&Arg::Value(v), body))
    }

    /// Computes a number once more ahead of an op, as a part of its layer, which
    /// may be run alone.
    fn compute_again(
        &mut self,
        number: &Arg,
        before: OpId,
        layer: Option<LayerId>,
        done: &mut HashMap<ValueId, ValueId>,
    ) -> Arg {
        let body = self.body(before);
        let Some((v, maker)) = number.id().and_then(|v| Some((v, self.maker(v, body)?))) else {
            return number.clone();
        };
        if let Some(&again) = done.get(&v) {
            return Arg::Value(again);
        }
        let mut op = self.program[maker].clone();
        let operands: Vec<_> = op.operands().collect();
        let mut again = HashMap::new();
        for operand in operands {
            let new = self.compute_again(&Arg::Value(operand), before, layer, done);
            again.insert(operand, new.id().unwrap_or(operand));
        }
        op.rename(|v| again[&v]);
        op.layer = layer;
        let made = self.like(v, vec![]);
        let op = self.insert(body, self.place(before), op, Some(made));
        done.insert(v, self.result(op));
        Arg::Value(self.result(op))
    }
}

const BUFFER: OpKind = OpKind::Buffer {
    slots: 0,
    bank: None,
    spare: 0,
};
const BUFFER_OP: &str = "voyager.alloc.default";
const WINDOW_OP: &str = "voyager.subview.default";

fn window_op(part: Part, source: ValueId) -> Op {
    let (kind, args) = part.into_window(source);
    Op::new(kind, WINDOW_OP, args)
}

/// The arguments of a DRAM buffer for one tensor.
fn buffer_args(shape: &[i64], dtype: crate::program::Dtype) -> Args {
    Args::positional([
        ("size", Arg::ints(shape)),
        ("dtype", Arg::Dtype(dtype)),
        ("space", Arg::Int(DRAM)),
        ("num_slots", Arg::Int(0)),
    ])
}

fn op_result(op: &Op) -> Option<ValueId> {
    op.results.first().copied()
}
