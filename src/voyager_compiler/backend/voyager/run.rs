//! Runs a compiled program on real tensors.
//!
//! Rust walks the loops, computes every index and copies between buffers and
//! tiles, on the memory of PyTorch's tensors. What PyTorch computes, a pass or
//! an op of the CPU, is asked of `interpreter.py`, one at a time.
use crate::estimator::scalar::{digit, Scalar};
use crate::program::{
    Arg, Arithmetic, Body, BodyId, Copy, Memory, Op, OpId, OpKind, Program, Source, ValueId,
};
use indexmap::IndexSet;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// A compiled program, and the nests of its kernels to be run alone.
#[pyclass(frozen)]
pub struct Compiled {
    whole: Arc<Code>,
    nests: Arc<Code>,
    /// By the name of a kernel: the body of its nest.
    kernels: HashMap<String, BodyId>,
}

impl Compiled {
    /// `built` is the program as `build_nests` leaves it, with the bodies this
    /// returns.
    pub fn new(program: Program, mut built: Program, nests: Vec<Body>) -> Self {
        let name = |nest: &Body| {
            let layer = built[*nest.order.first()?].layer?;
            Some(built.layers[layer].name.clone())
        };
        let kernels = nests.iter().zip(built.bodies.len()..);
        let kernels = kernels.filter_map(|(nest, body)| Some((name(nest)?, body)));
        Self {
            kernels: kernels.collect(),
            whole: Arc::new(Code::new(program)),
            nests: Arc::new(Code::new({
                built.bodies.extend(nests);
                built
            })),
        }
    }
    /// The program, or one of its kernels, and the body that runs.
    fn code(&self, kernel: Option<&str>) -> PyResult<(&Arc<Code>, BodyId)> {
        let Some(name) = kernel else {
            return Ok((&self.whole, 0));
        };
        let body = self.kernels.get(name);
        let body = body.map(|&body| (&self.nests, body));
        body.ok_or_else(|| PyValueError::new_err(format!("no kernel is called {name}")))
    }
}

/// What a tensor that a run is given behind the inputs is: where the module
/// stores it, or what one that a nest brings along holds (`Contents`), behind
/// its shape and its dtype.
#[derive(IntoPyObject)]
enum Stored {
    At(String),
    Holds(Vec<i64>, String, f64, Option<i64>),
}

#[pymethods]
impl Compiled {
    /// Each tensor that a run is given last, by name.
    #[pyo3(signature = (kernel=None))]
    fn weights(&self, kernel: Option<&str>) -> PyResult<Vec<(&str, Stored)>> {
        let (code, body) = self.code(kernel)?;
        let around = code.read_around(body);
        let weights = around.into_iter().filter_map(|v| {
            let value = &code.program.values[v];
            let Source::Weight { path, brought, .. } = &value.source else {
                return None;
            };
            let dtype = || value.computed_as.name().to_owned();
            let stored = match brought {
                None => Stored::At(path.clone()),
                Some(holds) => {
                    Stored::Holds(value.shape.clone(), dtype(), holds.fill, holds.more_keys)
                }
            };
            Some((&*value.name, stored))
        });
        Ok(weights.collect())
    }

    /// The kernels that pack a sparse matrix a kernel reads. Behind its inputs
    /// it is given the table of each, which they give behind their results.
    fn tables(&self, kernel: &str) -> PyResult<Vec<&str>> {
        let (code, body) = self.code(Some(kernel))?;
        let program = &code.program;
        let packer = |v| {
            let layer = program[program.maker(v)?].layer?;
            Some(&*program.layers[layer].name)
        };
        let around = code.read_around(body);
        Ok(around.into_iter().filter_map(packer).collect())
    }

    /// A run of the program, or of one kernel alone, on its inputs and all else
    /// it reads. A product that a loop computes row by row runs at once, but not
    /// when every step is wanted.
    fn start(&self, kernel: Option<&str>, tensors: Vec<Given>, every_step: bool) -> PyResult<Run> {
        let (code, body) = self.code(kernel)?;
        let inputs = code.program.bodies[body].inputs.iter().copied();
        let around = code.read_around(body);
        let given: Vec<_> = inputs.chain(around).collect();
        if tensors.len() != given.len() {
            return Err(PyValueError::new_err(format!(
                "{} tensors are read, and {} given",
                given.len(),
                tensors.len()
            )));
        }
        let mut held = vec![Held::Nothing; code.program.values.len()];
        for (v, tensor) in given.into_iter().zip(tensors) {
            held[v] = tensor.into();
        }
        Ok(Run {
            code: code.clone(),
            body,
            held,
            frames: vec![Frame {
                body,
                ..Frame::default()
            }],
            asked: None,
            every_step,
        })
    }

    /// The kernels that can run alone.
    #[getter]
    fn kernels(&self) -> HashSet<&str> {
        self.kernels.keys().map(|name| &**name).collect()
    }
}

/// A program with what a walk looks up at every op.
struct Code {
    program: Program,
    /// By op: what it reads or makes that nothing behind it in its body reads.
    done: Vec<Vec<ValueId>>,
    /// The loops over the rows of a product that may run them all at once.
    by_row: HashSet<OpId>,
}

impl Code {
    fn new(program: Program) -> Self {
        let mut done = vec![vec![]; program.next_op().index()];
        for body in &program.bodies {
            let made = body.order.iter().flat_map(|&op| &program[op].results);
            let own: HashSet<_> = body.inputs.iter().chain(made).copied().collect();
            let mut read: HashSet<_> = body.results.iter().filter_map(Arg::id).collect();
            for &op in body.order.iter().rev() {
                let reads = program.reads(op);
                let values = reads.iter().chain(&program[op].results);
                let ends = values.filter(|v| own.contains(v) && read.insert(**v));
                done[op.index()] = ends.copied().collect();
            }
        }
        let loops = program.bodies.iter().flat_map(|body| &body.order);
        Self {
            by_row: loops
                .copied()
                .filter(|&op| runs_by_row(&program, op))
                .collect(),
            done,
            program,
        }
    }

    /// What a body reads that it neither makes nor is given: tables that other
    /// nests make, then weights.
    fn read_around(&self, body: BodyId) -> Vec<ValueId> {
        let program = &self.program;
        let body = &program.bodies[body];
        let read = body.order.iter().flat_map(|&op| program.reads(op));
        let given_back = body.results.iter().flat_map(|arg| match arg {
            Arg::List(items) => items.iter(),
            one => std::slice::from_ref(one).iter(),
        });
        let mut around: IndexSet<_> = read.chain(given_back.filter_map(Arg::id)).collect();
        let made = body.order.iter().flat_map(|&op| &program[op].results);
        for v in body.inputs.iter().chain(made) {
            around.swap_remove(v);
        }
        let mut around: Vec<_> = around.into_iter().collect();
        around.sort_unstable_by_key(|&v| (program.maker(v).is_none(), v));
        around
    }

    /// The ops PyTorch runs for an op it is asked for, and what they give.
    fn asked(&self, id: OpId) -> (Vec<OpId>, Vec<Arg>) {
        let op = &self.program[id];
        if let OpKind::Pass(pass) = &op.kind {
            let body = &self.program.bodies[pass.body];
            return (body.order.clone(), body.results.clone());
        }
        (
            vec![id],
            op.results.iter().map(|&v| Arg::Value(v)).collect(),
        )
    }

    /// What PyTorch is given for it: all these ops read from around them.
    fn operands(&self, id: OpId) -> IndexSet<ValueId> {
        let (ops, results) = self.asked(id);
        let made: HashSet<_> = ops
            .iter()
            .flat_map(|&op| &self.program[op].results)
            .collect();
        let read = ops.iter().flat_map(|&op| self.program[op].operands());
        let read = read.chain(results.iter().filter_map(Arg::id));
        read.filter(|v| !made.contains(v)).collect()
    }
}

/// What a value holds during a run.
#[derive(Clone, Default)]
enum Held {
    #[default]
    Nothing,
    Number(Scalar),
    Tensor(Tile),
}

/// A tensor of PyTorch and where its elements are.
struct Storage {
    tensor: Py<PyAny>,
    /// Of its first element.
    address: usize,
    /// The bytes of an element.
    width: usize,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

/// A part of a tensor, counted in elements.
#[derive(Clone)]
struct Tile {
    storage: Arc<Storage>,
    start: i64,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

/// What Python hands over: a tensor with its address, the bytes of an element,
/// its shape and its strides, or a number.
#[derive(FromPyObject)]
enum Given {
    Tensor(Py<PyAny>, usize, usize, Vec<i64>, Vec<i64>),
    Int(i64),
    Float(f64),
}

impl From<Given> for Held {
    fn from(given: Given) -> Self {
        match given {
            Given::Int(n) => Self::Number(Scalar::Int(n)),
            Given::Float(x) => Self::Number(Scalar::Float(x)),
            Given::Tensor(tensor, address, width, shape, strides) => Self::Tensor(Tile {
                start: 0,
                shape: shape.clone(),
                strides: strides.clone(),
                storage: Arc::new(Storage {
                    tensor,
                    address,
                    width,
                    shape,
                    strides,
                }),
            }),
        }
    }
}

/// What Python is handed: a tensor, a part of one with its start, shape and
/// strides, or a number.
#[derive(IntoPyObject)]
enum Operand {
    Whole(Py<PyAny>),
    Part(Py<PyAny>, i64, Vec<i64>, Vec<i64>),
    Bool(bool),
    Int(i64),
    Float(f64),
}

/// A body that is running.
#[derive(Default)]
struct Frame {
    body: BodyId,
    /// The next op, by its place in the body.
    place: usize,
    /// The loop or branch that runs it; the program's own body has none.
    of: Option<OpId>,
    /// How many steps of its loop it does at once.
    rows: Option<i64>,
}

/// A program on its way through tensors.
#[pyclass]
pub struct Run {
    code: Arc<Code>,
    /// The body it runs.
    body: BodyId,
    /// By value.
    held: Vec<Held>,
    /// The bodies it is in, the innermost last.
    frames: Vec<Frame>,
    /// The op whose results PyTorch owes.
    asked: Option<OpId>,
    /// Whether a loop over rows takes them one by one.
    every_step: bool,
}

/// What PyTorch runs for an op, as Python makes a function of it.
#[derive(IntoPyObject)]
struct Call {
    /// The values it is given.
    reads: Vec<ValueId>,
    ops: Vec<PrimOp>,
    results: Vec<Arg>,
    /// The names a tensor dump gives to what is read and to what is made; none
    /// for what it leaves out.
    names: [Vec<String>; 2],
    /// Whether it makes a buffer in DRAM, which later ops fill.
    buffer: bool,
    /// Whether its result is memory of its own, also when PyTorch gives a view
    /// of what it reads.
    copies: bool,
}

/// An op of PyTorch: its arguments by place and by name, and the values it
/// makes.
#[derive(IntoPyObject)]
struct PrimOp {
    target: String,
    args: Vec<Arg>,
    kwargs: Vec<(String, Arg)>,
    makes: Vec<ValueId>,
}

#[pymethods]
impl Run {
    /// Goes on, with what the op asked for last `made`, to the next op that
    /// PyTorch runs: its number and its operands. None at the end.
    fn next(
        &mut self,
        py: Python<'_>,
        made: Vec<Given>,
    ) -> PyResult<Option<(usize, Vec<Operand>)>> {
        if let Some(op) = self.asked.take() {
            self.finish(op, made.into_iter().map(Held::from).collect())
                .map_err(PyRuntimeError::new_err)?;
        }
        self.asked = py.detach(|| self.walk()).map_err(PyRuntimeError::new_err)?;
        let Some(op) = self.asked else {
            return Ok(None);
        };
        let operands = self.code.operands(op).into_iter();
        let operands = operands.map(|v| self.operand(py, &Arg::Value(v)));
        Ok(Some((op.index(), operands.collect::<PyResult<_>>()?)))
    }

    /// What PyTorch runs for the op it is asked for.
    fn call(&self) -> Option<Call> {
        let id = self.asked?;
        let program = &self.code.program;
        let op = &program[id];
        let (ops, results) = self.code.asked(id);
        let reads: Vec<_> = self.code.operands(id).into_iter().collect();
        let names = |values: &[ValueId]| -> Vec<_> {
            let names = values.iter().map(|&v| program.values[v].name.clone());
            names.collect()
        };
        let in_dram = |&v: &ValueId| program.values[v].memory == Memory::Dram;
        let computes = match op.kind {
            OpKind::Pass(_) => true,
            OpKind::Host { computes } => computes,
            _ => false,
        };
        let moved = matches!(op.kind, OpKind::Buffer { .. } | OpKind::Host { .. });
        let buffer = !computes && moved && op.results.iter().any(in_dram);
        let ops = ops.into_iter().map(|id| {
            let op = &program[id];
            let by_place = op.args.by_place().iter().map(|(_, arg)| arg.clone());
            PrimOp {
                target: op.target.clone(),
                args: by_place.collect(),
                kwargs: op.args.by_name().to_vec(),
                makes: op.results.clone(),
            }
        });
        Some(Call {
            ops: ops.collect(),
            results,
            names: [
                names(if computes { &reads } else { &[] }),
                names(if computes || buffer { &op.results } else { &[] }),
            ],
            reads,
            buffer,
            copies: matches!(op.kind, OpKind::Host { .. }),
        })
    }

    /// What the program gives, once it is at its end, lists written out.
    fn results(&self, py: Python<'_>) -> PyResult<Vec<Option<Operand>>> {
        let results = self.code.program.bodies[self.body].results.iter();
        let results = results.flat_map(|arg| match arg {
            Arg::List(items) => items.iter(),
            one => std::slice::from_ref(one).iter(),
        });
        let results = results.map(|arg| match arg {
            Arg::None => Ok(None),
            arg => self.operand(py, arg).map(Some),
        });
        results.collect()
    }
}

impl Run {
    /// Runs up to the next op that PyTorch computes; None at the end.
    fn walk(&mut self) -> Result<Option<OpId>, String> {
        let code = self.code.clone();
        while let Some(frame) = self.frames.last_mut() {
            let body = &code.program.bodies[frame.body];
            let Some(&id) = body.order.get(frame.place) else {
                self.leave_body()?;
                continue;
            };
            frame.place += 1;
            let op = &code.program[id];
            let results = self.run(id, op);
            match results.map_err(|e| format!("{}: {e}", op.name))? {
                Step::Done(results) => self.finish(id, results)?,
                Step::Entered => {}
                Step::Asks => return Ok(Some(id)),
            }
        }
        Ok(None)
    }

    /// Runs one op, or tells who does.
    fn run(&mut self, id: OpId, op: &Op) -> Result<Step, String> {
        let done = |copied: bool| match copied {
            true => Step::Done(vec![]),
            false => Step::Asks,
        };
        Ok(match &op.kind {
            OpKind::Number(operator) => {
                let given = op.args.given().iter().map(|(_, arg)| self.number(arg));
                let operands = match *given.collect::<Result<Vec<_>, _>>()? {
                    [a, b] => [a, b, b],
                    [a, b, c] => [a, b, c],
                    _ => return Err("it takes two or three numbers".into()),
                };
                let result = operator.of(operands);
                let result = result.map_err(|()| format!("no result for {operands:?}"))?;
                Step::Done(vec![Held::Number(result)])
            }
            OpKind::Unravel { lengths } => {
                let step = self.integer(op.args.get("linear"))?;
                let mut inner = 1;
                let indices = lengths.iter().rev().map(|&length| {
                    let index = digit(step, inner, length);
                    inner *= length;
                    Held::Number(Scalar::Int(index))
                });
                let mut indices: Vec<_> = indices.collect();
                indices.reverse();
                Step::Done(indices)
            }
            OpKind::Window {
                sizes,
                steps,
                dropped,
            } => Step::Done(vec![Held::Tensor(self.window(op, sizes, steps, dropped)?)]),
            OpKind::Load(copy) => done(self.copy_block(op, copy, ["src", "dst"])?),
            OpKind::Store(copy) => done(self.copy_block(op, copy, ["dst", "src"])?),
            OpKind::Insert => {
                let [from, to] = ["src", "dst"].map(|name| op.args.get(name));
                let (source, target) = (self.tile(from)?, self.tile(to)?);
                done(
                    self.same_elements(from, to)? && source.shape == target.shape && {
                        source.copy_to(target);
                        true
                    },
                )
            }
            OpKind::Loop { .. } => {
                let carried = op.args.get("carried").items().iter();
                let carried = carried.map(|arg| self.held(arg));
                self.enter_step(id, carried.collect::<Result<_, _>>()?)?;
                Step::Entered
            }
            OpKind::Branch { yes, no } => {
                let holds = self.holds(op.args.get("predicate"))?;
                self.frames.push(Frame {
                    body: if holds { *yes } else { *no },
                    of: Some(id),
                    ..Frame::default()
                });
                Step::Entered
            }
            _ => Step::Asks,
        })
    }

    /// Starts the next step of a loop on what it carries, or ends the loop.
    fn enter_step(&mut self, id: OpId, carried: Vec<Held>) -> Result<(), String> {
        let code = self.code.clone();
        let OpKind::Loop { body, end, .. } = code.program[id].kind else {
            return Err("only a loop has steps".into());
        };
        let Some(&Held::Number(Scalar::Int(index))) = carried.first() else {
            return Err("the first value a loop carries is its index".into());
        };
        if index >= end {
            return self.finish(id, carried);
        }
        let inputs = &code.program.bodies[body].inputs;
        for (&v, value) in inputs.iter().zip(carried) {
            self.held[v] = value;
        }
        let at_once = !self.every_step && code.by_row.contains(&id);
        self.frames.push(Frame {
            body,
            of: Some(id),
            rows: at_once.then_some(end - index),
            ..Frame::default()
        });
        Ok(())
    }

    fn leave_body(&mut self) -> Result<(), String> {
        let Some(Frame { body, of, rows, .. }) = self.frames.pop() else {
            return Ok(());
        };
        let Some(id) = of else {
            return Ok(());
        };
        let code = self.code.clone();
        let OpKind::Loop { end, .. } = code.program[id].kind else {
            return self.finish(id, vec![]);
        };
        if rows.is_some() {
            return self.finish(id, vec![Held::Number(Scalar::Int(end))]);
        }
        let results = code.program.bodies[body].results.iter();
        let carried = results.map(|arg| self.held(arg));
        let carried = carried.collect::<Result<_, _>>()?;
        self.enter_step(id, carried)
    }

    /// Keeps the results of an op and lets go of what is read no more.
    fn finish(&mut self, id: OpId, results: Vec<Held>) -> Result<(), String> {
        let op = &self.code.program[id];
        if results.len() != op.results.len() {
            return Err(format!(
                "{}: {} results, not {}",
                op.name,
                results.len(),
                op.results.len()
            ));
        }
        for (&v, result) in op.results.iter().zip(results) {
            self.held[v] = result;
        }
        for &v in &self.code.done[id.index()] {
            self.held[v] = Held::Nothing;
        }
        Ok(())
    }

    fn held(&self, arg: &Arg) -> Result<Held, String> {
        Ok(match arg {
            Arg::Value(v) => match &self.held[*v] {
                Held::Nothing => {
                    let name = &self.code.program.values[*v].name;
                    return Err(format!("{name} holds nothing"));
                }
                held => held.clone(),
            },
            Arg::Float(x) => Held::Number(Scalar::Float(*x)),
            _ => {
                let number = arg.int().ok_or_else(|| format!("{arg:?} is no number"))?;
                Held::Number(Scalar::Int(number))
            }
        })
    }
    fn number(&self, arg: &Arg) -> Result<Scalar, String> {
        match self.held(arg)? {
            Held::Number(number) => Ok(number),
            _ => Err("a tensor where a number is read".into()),
        }
    }
    fn integer(&self, arg: &Arg) -> Result<i64, String> {
        let number = self.number(arg)?;
        number
            .integer()
            .map_err(|()| format!("{number:?} is no index"))
    }
    /// Whether a condition holds: a number, or a bool that PyTorch computed.
    fn holds(&self, arg: &Arg) -> Result<bool, String> {
        match self.held(arg)? {
            Held::Number(number) => Ok(number.truth()),
            Held::Tensor(tile) if tile.storage.width == 1 && !tile.shape.contains(&0) => {
                // Safety: the tile is in the tensor, has an element, and its
                // elements are bytes.
                Ok(unsafe { *(tile.address() as *const u8) } != 0)
            }
            _ => Err("a condition that is no bool".into()),
        }
    }
    fn tile(&self, arg: &Arg) -> Result<&Tile, String> {
        match arg.id().map(|v| &self.held[v]) {
            Some(Held::Tensor(tile)) => Ok(tile),
            _ => Err("no tensor where one is read".into()),
        }
    }

    /// A value as Python takes it.
    fn operand(&self, py: Python<'_>, arg: &Arg) -> PyResult<Operand> {
        let held = self.held(arg).map_err(PyRuntimeError::new_err)?;
        let truth = arg.id().is_some_and(|v| {
            let dtype = self.code.program.values[v].computed_as;
            dtype.name() == "bool"
        });
        Ok(match held {
            Held::Number(Scalar::Float(x)) => Operand::Float(x),
            Held::Number(number) if truth => Operand::Bool(number.truth()),
            Held::Number(Scalar::Int(n)) => Operand::Int(n),
            Held::Tensor(tile) => tile.operand(py),
            Held::Nothing => unreachable!("`held` refuses it"),
        })
    }

    /// The part of a buffer that an op names. In a loop that runs all its rows
    /// at once, one row stands for all of them.
    fn window(
        &self,
        op: &Op,
        sizes: &[i64],
        steps: &[i64],
        dropped: &[usize],
    ) -> Result<Tile, String> {
        let mut tile = self.tile(op.args.get("source"))?.clone();
        let offsets = op.args.get("offsets").items();
        if [offsets.len(), sizes.len(), steps.len()] != [tile.shape.len(); 3] {
            return Err(format!("a window of {sizes:?} on {:?}", tile.shape));
        }
        let rows = self.frames.last().and_then(|frame| {
            let index = self.code.program.bodies[frame.body].inputs.first()?;
            Some((Arg::Value(*index), frame.rows?))
        });
        for (dim, offset) in offsets.iter().enumerate() {
            let size = match &rows {
                Some((index, rows)) if index == offset => *rows,
                _ => sizes[dim],
            };
            tile.cut(dim, self.integer(offset)?, size, steps[dim])?;
        }
        let kept = |list: &[i64]| {
            let kept = (0..list.len()).filter(|dim| !dropped.contains(dim));
            kept.map(|dim| list[dim]).collect()
        };
        (tile.shape, tile.strides) = (kept(&tile.shape), kept(&tile.strides));
        Ok(tile)
    }

    /// Whether two values hold elements of one dtype, so that bytes can move
    /// between them.
    fn same_elements(&self, one: &Arg, other: &Arg) -> Result<bool, String> {
        let values = &self.code.program.values;
        let dtype = |arg: &Arg| arg.id().map(|v| values[v].computed_as);
        let width = |arg| Ok::<_, String>(self.tile(arg)?.storage.width);
        Ok(dtype(one) == dtype(other) && width(one)? == width(other)?)
    }

    /// Copies a block of a buffer into a tile, or a tile into its block; false
    /// when PyTorch has to convert or to fill in another value than zero.
    fn copy_block(&self, op: &Op, copy: &Copy, [buffer, tile]: [&str; 2]) -> Result<bool, String> {
        let (buffer, tile) = (op.args.get(buffer), op.args.get(tile));
        let same = self.same_elements(buffer, tile)?;
        let (mut block, tile) = (self.tile(buffer)?.clone(), self.tile(tile)?);
        let offsets = op.args.get("offsets").items();
        let rank = block.shape.len();
        if offsets.len() != rank || tile.shape.len() != rank {
            return Err(format!(
                "a copy between {:?} and {:?} at {} offsets",
                block.shape,
                tile.shape,
                offsets.len()
            ));
        }
        // The tile with its dims in the order of the buffer's.
        let mut landing = tile.clone();
        for (dim, &source) in copy.order.iter().enumerate() {
            landing.shape[source] = tile.shape[dim];
            landing.strides[source] = tile.strides[dim];
        }
        let whole = landing.shape.clone();
        for dim in 0..rank {
            let mut first = self.integer(&offsets[dim])?;
            let (mut skipped, mut moved) = (0, whole[dim]);
            if let Some(pad) = copy.pad.get(dim) {
                first -= pad;
                let inside = [first, first + moved].map(|n| n.clamp(0, block.shape[dim]));
                (skipped, moved) = (inside[0] - first, inside[1] - inside[0]);
                first = inside[0];
            } else if let (Some(count), true) = (copy.count.get(dim), copy.order.is_empty()) {
                moved = moved.min(self.integer(count)?);
            }
            block.cut(dim, first, moved, 1)?;
            if moved > 0 {
                landing.cut(dim, skipped, moved, 1)?;
            } else {
                landing.shape[dim] = 0;
            }
        }
        let filled = !copy.pad.is_empty() && landing.shape != whole;
        if !same || (filled && copy.fill != 0.) {
            return Ok(false);
        }
        if matches!(op.kind, OpKind::Store(_)) {
            landing.copy_to(&block);
            return Ok(true);
        }
        if filled {
            tile.clear();
        }
        block.copy_to(&landing);
        Ok(true)
    }
}

/// How an op went.
enum Step {
    Done(Vec<Held>),
    /// A body of it runs next.
    Entered,
    Asks,
}

impl Tile {
    /// Keeps `size` elements of a dim, every `step`-th from `first` on.
    fn cut(&mut self, dim: usize, first: i64, size: i64, step: i64) -> Result<(), String> {
        let length = self.shape[dim];
        let end = if size == 0 {
            first
        } else {
            first + (size - 1) * step + 1
        };
        if first < 0 || size < 0 || end > length {
            return Err(format!(
                "elements {first} to {end} of dim {dim} of {:?} are outside",
                self.storage.shape
            ));
        }
        self.start += first * self.strides[dim];
        self.shape[dim] = size;
        self.strides[dim] *= step;
        Ok(())
    }

    fn operand(&self, py: Python<'_>) -> Operand {
        let tensor = self.storage.tensor.clone_ref(py);
        let memory = (&self.storage.shape, &self.storage.strides);
        if self.start == 0 && memory == (&self.shape, &self.strides) {
            return Operand::Whole(tensor);
        }
        Operand::Part(tensor, self.start, self.shape.clone(), self.strides.clone())
    }

    fn address(&self) -> usize {
        self.storage.address + self.start as usize * self.storage.width
    }

    /// Copies its elements to a tile of the same shape and dtype.
    fn copy_to(&self, other: &Tile) {
        let width = self.storage.width as isize;
        let steps = self.strides.iter().zip(&other.strides);
        let steps = steps.map(|(&from, &to)| [from as isize * width, to as isize * width]);
        let axes = axes(&self.shape, steps);
        if self.shape.contains(&0) {
            return;
        }
        // Safety: `cut` keeps every element inside the tensors, which both
        // tiles keep alive, and only this run writes them.
        unsafe {
            copy_elements(
                self.address() as *const u8,
                other.address() as *mut u8,
                &axes,
                width as usize,
            )
        }
    }

    /// Sets its elements to zero.
    fn clear(&self) {
        let width = self.storage.width as isize;
        let steps = self.strides.iter().map(|&step| [0, step as isize * width]);
        let zero = [0u8; 16];
        let axes = axes(&self.shape, steps);
        if self.shape.contains(&0) {
            return;
        }
        // Safety: as in `copy_to`; `zero` is as wide as the widest dtype.
        unsafe {
            copy_elements(
                zero.as_ptr(),
                self.address() as *mut u8,
                &axes,
                width as usize,
            )
        }
    }
}

/// The elements a copy across the lines of a tensor moves along one dim before
/// it goes on in the other, so that the lines it reads stay in the cache.
const BLOCK: usize = 16;

/// A dim of a copy: its length, and the bytes from one element to the next in
/// what it reads and in what it writes.
#[derive(Clone, Copy)]
struct Axis {
    length: usize,
    steps: [isize; 2],
}

/// The dims of a copy, the last one the closest together where it writes;
/// neighbors without a gap between them are one.
fn axes(shape: &[i64], steps: impl Iterator<Item = [isize; 2]>) -> Vec<Axis> {
    let axes = shape.iter().zip(steps).filter(|(&length, _)| length != 1);
    let mut axes: Vec<_> = axes.collect();
    axes.sort_by_key(|(_, steps)| std::cmp::Reverse(steps[1]));
    let mut joined: Vec<Axis> = vec![];
    for (&length, steps) in axes {
        let length = length as usize;
        match joined.last_mut() {
            Some(outer) if outer.steps == steps.map(|step| step * length as isize) => {
                outer.length *= length;
                outer.steps = steps;
            }
            _ => joined.push(Axis { length, steps }),
        }
    }
    joined
}

/// Copies elements of `width` bytes.
///
/// # Safety
/// Every element the axes reach must lie in memory that `from` may be read in
/// and `to` written in.
unsafe fn copy_elements(from: *const u8, to: *mut u8, axes: &[Axis], width: usize) {
    unsafe fn each<T: std::marker::Copy>(from: *const u8, to: *mut u8, axis: &Axis) {
        for i in 0..axis.length as isize {
            let value = from.offset(i * axis.steps[0]).cast::<T>().read_unaligned();
            to.offset(i * axis.steps[1])
                .cast::<T>()
                .write_unaligned(value);
        }
    }
    match axes {
        [] => std::ptr::copy(from, to, width),
        [axis] if axis.steps == [width as isize; 2] => {
            std::ptr::copy(from, to, axis.length * width);
        }
        [axis] if width == 1 => each::<u8>(from, to, axis),
        [axis] if width == 2 => each::<u16>(from, to, axis),
        [axis] if width == 4 => each::<u32>(from, to, axis),
        [axis] if width == 8 => each::<u64>(from, to, axis),
        [axis, inner] if inner.length > BLOCK && inner.steps[0] != width as isize => {
            for start in (0..inner.length).step_by(BLOCK) {
                let part = Axis {
                    length: BLOCK.min(inner.length - start),
                    ..*inner
                };
                let [from_step, to_step] = inner.steps.map(|step| step * start as isize);
                let (from, to) = (from.offset(from_step), to.offset(to_step));
                copy_elements(from, to, &[*axis, part], width);
            }
        }
        [axis, inner @ ..] => {
            for i in 0..axis.length as isize {
                let (from, to) = (from.offset(i * axis.steps[0]), to.offset(i * axis.steps[1]));
                copy_elements(from, to, inner, width);
            }
        }
    }
}

/// A step of a loop over the rows of a product.
struct RowStep<'a> {
    /// The windows on the step's own row, by what they give.
    windows: HashMap<ValueId, OpId>,
    pass: OpId,
    inserts: Vec<&'a Op>,
}

/// Whether a loop runs a product row by row, so that all rows at once give the
/// same: a step's one pass keeps the rows apart, and the step reads and writes
/// only its own row of what the loop changes.
fn runs_by_row(program: &Program, id: OpId) -> bool {
    let OpKind::Loop { body, step: 1, .. } = program[id].kind else {
        return false;
    };
    let Some(RowStep {
        windows,
        pass,
        inserts,
    }) = row_step(program, body)
    else {
        return false;
    };
    let row_of = |v: &ValueId| windows.get(v).map(|&window| &program[window].args);
    let memory = |mut v: ValueId| {
        while let Some(source) = program.lies_in(v) {
            v = source;
        }
        v
    };
    let reads = program.reads(pass);
    let writes_own_row = |insert: &Op| {
        let [source, target] = ["src", "dst"].map(|name| insert.args.get(name).id());
        let (Some(source), Some(target)) = (source, target) else {
            return false;
        };
        let apart =
            |read: &ValueId| memory(*read) != memory(target) || row_of(read) == row_of(&target);
        program[pass].results.contains(&source)
            && windows.contains_key(&target)
            && reads.iter().all(apart)
    };
    keeps_rows_apart(program, pass, &windows) && inserts.into_iter().all(writes_own_row)
}

/// The step of a loop whose body does nothing but one pass on windows, each on
/// one row at the loop's index or the same in every step. The pass does not
/// read the index.
fn row_step(program: &Program, body: BodyId) -> Option<RowStep<'_>> {
    let body = &program.bodies[body];
    let (&[index], &[Arg::Value(next)]) = (&body.inputs[..], &body.results[..]) else {
        return None;
    };
    let mut windows = HashMap::new();
    let mut passes = vec![];
    let mut inserts = vec![];
    for &id in &body.order {
        let op = &program[id];
        match &op.kind {
            OpKind::Number(Arithmetic::Add) if op.results == [next] => {
                let added = [op.args.get("input"), op.args.get("other")];
                if added != [&Arg::Value(index), &Arg::Int(1)] {
                    return None;
                }
            }
            OpKind::Window {
                sizes,
                steps,
                dropped,
            } => {
                let offsets = op.args.get("offsets").items();
                let moving = (0..offsets.len()).filter(|&dim| offsets[dim].id() == Some(index));
                let on_row = op.operands().any(|v| windows.contains_key(&v));
                match moving.collect::<Vec<_>>()[..] {
                    _ if on_row => return None,
                    [] => continue,
                    // The rows are the dim before the last.
                    [row] if (sizes[row], steps[row]) == (1, 1) && !dropped.contains(&row) => {
                        let behind = row + 1..sizes.len();
                        if behind.filter(|dim| !dropped.contains(dim)).count() != 1 {
                            return None;
                        }
                    }
                    _ => return None,
                }
                windows.insert(op.results[0], id);
            }
            OpKind::Pass(_) => passes.push(id),
            OpKind::Insert => inserts.push(op),
            _ => return None,
        }
    }
    let [pass] = passes[..] else {
        return None;
    };
    let counts = |v: &ValueId| [index, next].contains(v);
    if program.reads(pass).iter().any(counts) {
        return None;
    }
    Some(RowStep {
        windows,
        pass,
        inserts,
    })
}

/// Whether a pass is a product of the rows in `windows` with one whole weight
/// and elementwise ops behind it, so that no row of its results depends on
/// another row or on which row it is.
fn keeps_rows_apart(program: &Program, pass: OpId, windows: &HashMap<ValueId, OpId>) -> bool {
    let OpKind::Pass(pass) = &program[pass].kind else {
        return false;
    };
    let calls = &program.bodies[pass.body].order;
    let mut of_row: HashSet<ValueId> = windows.keys().copied().collect();
    for (place, &id) in calls.iter().enumerate() {
        let op = &program[id];
        let same_for_all = |v: &ValueId| {
            let shape = &program.values[*v].shape;
            shape.len() < 2 || shape[shape.len() - 2] == 1
        };
        // Scales given along the rows are told apart by the row's number.
        let along_rows = match &op.kind {
            OpKind::Quantize(blocks) | OpKind::Dequantize(blocks) => {
                let rank = op.operands().next().map(|v| program.values[v].shape.len());
                rank.is_none_or(|rank| blocks.dims.iter().any(|dim| dim + 2 == rank))
            }
            _ => false,
        };
        let apart = match &op.kind {
            OpKind::Gemm(gemm) if place == 0 => {
                let mut operands = op.operands();
                let input = operands.next().is_some_and(|v| of_row.contains(&v));
                let swapped = gemm.input_swapped || gemm.weight_swapped || gemm.result_swapped;
                input && !swapped && operands.all(|v| !of_row.contains(&v))
            }
            kind => {
                let mut operands = op.operands();
                let fits = |v| of_row.contains(&v) || same_for_all(&v);
                place > 0 && kind.elementwise() && !along_rows && operands.all(fits)
            }
        };
        if !apart {
            return false;
        }
        of_row.extend(&op.results);
    }
    true
}
