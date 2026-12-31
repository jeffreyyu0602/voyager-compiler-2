//! What the planner finds out about a kernel once, for all its tiles: what each
//! op reads and from where, and which loops the dims follow.
use super::moves::{Access, Copy, Run, Taken};
use super::refusal::Refusal;
use super::Units;
use crate::codegen::axes::{relate, Axes, Dims, Factor, Factors, Tiled};
use crate::codegen::backend::Rows;
use crate::codegen::bufferize::Dtypes;
use crate::codegen::ir::folds::{sides, Join, Taps};
use crate::codegen::ir::matrix::place;
use crate::codegen::ir::module::{Contents, Error, IdMap, IdSet, Module, OpId, Type, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::Move;
use crate::codegen::memory::Widths;
use crate::codegen::plan::{gcd, Dtype, Stretch};
use std::collections::HashSet;

pub struct Kernel<'a> {
    pub module: &'a Module,
    pub dtypes: &'a Dtypes,
    pub widths: &'a Widths,
    /// The values its region reads from outside, in the order it first does.
    pub inputs: Vec<ValueId>,
    /// The ops that a unit computes, in program order.
    pub steps: Vec<Step>,
    /// What each result of the kernel is.
    pub results: Vec<Operand>,
    /// The access of each as `Load::apart`.
    pub stored_apart: Vec<Vec<Option<Access>>>,
    pub loads: Vec<Load>,
    /// The dims of each value that a step computes.
    pub dims: IdMap<ValueId, Dims>,
    /// Those of the tiles of which something reads a part of a dim that is several
    /// axes: with each axis in a dim of its own, and how many elements each has.
    pub split: IdMap<ValueId, (Dims, Vec<i64>)>,
    /// Those of the tiles with the innermost dim split in two, by how many of its axes
    /// are the outer one, less one.
    pub apart: IdMap<ValueId, Vec<Dims>>,
    /// The computed values that are pieces of a result, each stored to its place.
    pub pieces: IdSet<ValueId>,
    /// How many steps and results read it.
    pub reads: IdMap<ValueId, usize>,
    pub axes: Axes,
    /// The axes of each dim of the loop: of the matrix op's, or each axis on its own.
    pub shape: Vec<Vec<usize>>,
    pub matrix_op: Option<MatrixOp>,
    /// By result, how it lies where it is stored, if it is a piece of a tensor that another
    /// op makes.
    pub longest_runs: Vec<Option<Stretch>>,
    /// The same of its inputs.
    pub input_runs: Vec<Option<Stretch>>,
    /// By result and by input, the table of where its blocks of rows start, if it is such.
    pub result_tables: Vec<Option<Rows>>,
    pub input_tables: Vec<Option<Rows>>,
}

/// The matrix op of a kernel.
pub struct MatrixOp {
    pub op: OpId,
    pub window: Option<Taps>,
    /// The dims of its loop: those of its result, then the reduction.
    pub dims: Dims,
    /// Which of them the features are.
    pub features: usize,
    /// How many ahead of all others are dims of both operands.
    pub batch: usize,
}

pub struct Step {
    pub op: OpId,
    /// One for each value the op names, in that order.
    pub operands: Vec<Operand>,
    pub results: Vec<ValueId>,
}

/// A value that an op reads, or a result of the kernel.
pub struct Operand {
    pub value: ValueId,
    pub from: From,
    /// Where its elements lie in what it is moved from.
    pub access: Access,
    /// What that is of each dim of a computed value; None for all of it.
    pub taken: Option<Vec<Taken>>,
    /// The casts behind that, which run in the pass that reads it.
    pub casts: Vec<OpId>,
    /// The expand that repeats some of it, which the fetch does.
    pub expand: Option<OpId>,
    /// As the op reads them.
    pub dims: Dims,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum From {
    /// An input of the kernel, by position, that the instruction holds.
    Constant(usize),
    /// An array of a sparse operand, by the input it is.
    Outliers(usize),
    Load(usize),
    /// A value that a step computes.
    Made(ValueId),
}

/// A tile that is loaded.
pub struct Load {
    /// The input, by position.
    pub input: usize,
    pub access: Access,
    pub copy: Copy,
    /// The access with the innermost dim split in two, as `Kernel::apart` has the dims
    /// of a tile.
    pub apart: Vec<Option<Access>>,
    pub reach: Option<Reach>,
}

/// An image of which a load brings what the windows of a tile reach, also outside
/// of it.
pub struct Reach {
    pub taps: Taps,
    pub fill: f64,
    /// Where the rows and columns stand in the tile.
    pub dims: [usize; 2],
    /// Those of what the windows give.
    pub made: [Vec<Factor>; 2],
}

impl MatrixOp {
    /// The dims of its loop: batch dims, rows, features, reduction; of a conv the batch, the
    /// features, rows and columns, and the reduction.
    fn of(module: &Module, op: OpId, operands: &[Dims], result: &Dims) -> Result<Self, Refusal> {
        let window = module.taps(op).map_err(invalid)?;
        let matrix = module.matrix(op).map_err(invalid)?;
        let (Some(matrix), Some(both)) = (matrix, module.matrix_operands(op)) else {
            return Err(Refusal::invalid("a kernel's matrix op is none"));
        };
        let [input, weight] = both.map(|place| &operands[place]);
        let [of_input, of_weight, of_result] = &matrix.orders;
        let of = |dims: &Dims, order: &str, letter| {
            let place = place(order, letter, dims.len());
            // A vector has no rows, or no features.
            place.map_or(vec![], |dim| dims[dim].clone())
        };
        let letters = if window.is_some() { "bnhw" } else { "rn" };
        let ahead = result.len().saturating_sub(of_result.len());
        let mut dims: Dims = result[..ahead].to_vec();
        dims.extend(letters.chars().map(|letter| of(result, of_result, letter)));
        dims.push(of(input, of_input, 'k'));
        let has_batch = weight.len() > of_weight.len();
        Ok(Self {
            op,
            features: if window.is_some() { 1 } else { dims.len() - 2 },
            batch: match window {
                Some(_) => 1,
                None if has_batch => dims.len() - 3,
                None => 0,
            },
            window,
            dims,
        })
    }
}

impl Reach {
    /// How many rows or columns the windows of a tile reach.
    pub fn size(&self, side: usize, tiled: &Tiled<'_>) -> i64 {
        let Taps {
            size,
            stride,
            dilation,
            ..
        } = self.taps;
        (tiled.size(&self.made[side]) - 1) * stride[side] + (size[side] - 1) * dilation[side] + 1
    }
}

impl Operand {
    /// Whether both are the same elements in the same dims.
    pub fn is_same(&self, other: &Self) -> bool {
        (self.from, &self.access, &self.casts) == (other.from, &other.access, &other.casts)
    }
}

impl From {
    pub fn made(self) -> Option<ValueId> {
        match self {
            Self::Made(value) => Some(value),
            _ => None,
        }
    }
}

pub fn invalid(error: Error) -> Refusal {
    Refusal::invalid(error.reason)
}

impl<'a> Kernel<'a> {
    pub fn read(
        module: &'a Module,
        kernel: OpId,
        dtypes: &'a Dtypes,
        widths: &'a Widths,
        units: &dyn Units,
    ) -> Result<Self, Refusal> {
        let mut reader = Reader::new(module, kernel, units);
        let Some((&end, body)) = module[module[kernel].regions[0]].operations.split_last() else {
            return Err(Refusal::invalid("a kernel without ops"));
        };
        let given = module[end].named_values().into_iter();
        let given: Vec<ValueId> = given.map(|(_, value)| value).collect();
        let cats = body.iter().filter(|&&op| module[op].target == ops::CAT);
        let joined = cats.flat_map(|&op| module[op].all_input_values());
        for value in given.iter().copied().chain(joined) {
            reader.claim_cast(value)?;
        }
        reader.claim_narrowing(body, widths)?;
        let is_matrix_op = |op: &&OpId| units.is_matrix_op(module, **op);
        let mut matrix_ops = body.iter().filter(is_matrix_op);
        if let Some(&op) = matrix_ops.next() {
            for value in module[op].all_input_values() {
                reader.claim_cast(value)?;
            }
        }
        if matrix_ops.next().is_some() {
            return Err(Refusal::limit("a kernel with two matrix ops"));
        }
        let mut steps = vec![];
        for &op in body {
            if reader.is_step(op)? {
                let is_cat = module[op].target == ops::CAT;
                if !is_cat {
                    units.check(module, op)?;
                }
                steps.push(reader.step(op)?);
            }
        }
        let results = given.iter().map(|&value| reader.operand(None, value));
        let mut results = results.collect::<Result<Vec<_>, _>>()?;
        for value in results.iter().filter_map(|result| result.from.made()) {
            *reader.reads.entry(value).or_default() += 1;
        }
        let Reader {
            mut factors,
            inputs,
            mut loads,
            dims,
            reads,
            matrix_op,
            ..
        } = reader;

        let loops = match &matrix_op {
            Some(matrix_op) => matrix_op.dims.clone(),
            None => loops_of(module, &steps, &dims),
        };
        if matrix_op.is_none() && units.joins_chains() {
            factors = join_chains(module, factors, &steps, &dims, &loops);
        }
        let read = steps.iter().flat_map(|step| &step.operands);
        // A cat that is only a result lies on chip in its pieces.
        let is_joined = |step: &&Step| {
            let is_cat = module[step.op].target == ops::CAT;
            !is_cat || !is_result(module, step.op)
        };
        let made = steps.iter().filter(is_joined);
        let made = made.flat_map(|step| module[step.op].results.iter().chain(&step.results));
        let read = read.map(|operand| &operand.dims);
        let all: Vec<_> = read.chain(made.map(|value| &dims[value])).collect();
        let mut axes = share_loops(factors, &loads, &all).finish(&loops, matrix_op.is_some(), all);
        let packs = |step: &&Step| module[step.op].target == ops::QUANTIZE_MX_OUTLIER;
        let packer = steps.iter().find(packs);
        let axes_of = |axes: &Axes, dims: &Dims| -> Vec<Vec<usize>> {
            dims.iter().map(|dim| axes.of(dim).collect()).collect()
        };
        let shape = match (&matrix_op, packer.and_then(|step| step.results.last())) {
            (Some(matrix_op), _) => axes_of(&axes, &matrix_op.dims),
            // The blocks of outliers are rows and a slice.
            (_, Some(codes)) => axes_of(&axes, &dims[codes]),
            _ => {
                for axis in &mut axes.axes {
                    axis.whole |= !axis.outside.is_empty();
                }
                keep_vectors(&mut axes, &loops, units.lanes());
                (0..axes.loops).map(|axis| vec![axis]).collect()
            }
        };
        for load in &mut loads {
            load.apart = load.access.with_rows_apart(&mut axes);
        }
        let stored = results
            .iter()
            .map(|result| result.access.with_rows_apart(&mut axes));
        let stored_apart = stored.collect();
        let read = || steps.iter().flat_map(|step| &step.operands).chain(&results);
        let mut split = IdMap::default();
        for (value, operand) in read().filter_map(|operand| Some((operand.from.made()?, operand))) {
            let several = |dim: &Vec<Factor>| axes.of(dim).count() > 1;
            let is_apart = match operand.access.taken(module.shape(value)) {
                Ok(taken) => {
                    let mut dims = taken.iter().zip(&dims[&value]);
                    dims.any(|(taken, dim)| !taken.is_whole && several(dim))
                }
                Err(_) => true,
            };
            if !is_apart || split.contains_key(&value) {
                continue;
            }
            let (dims, shape) = axes.split(&dims[&value]);
            let mut others = read().filter(|other| other.from == From::Made(value));
            if others.all(|other| other.access.taken(&shape).is_ok()) {
                split.insert(value, (dims, shape));
            }
        }
        let read = steps.iter_mut().flat_map(|step| &mut step.operands);
        for operand in read.chain(&mut results) {
            if let Some(from) = operand.from.made() {
                let shape = split
                    .get(&from)
                    .map_or(module.shape(from), |(_, shape)| shape);
                let taken = operand.access.taken(shape)?;
                let is_part = taken.iter().any(|taken| !taken.is_whole);
                operand.taken = is_part.then_some(taken);
            }
        }
        let rows = dims.iter().map(|(&value, dims)| {
            let held = split.get(&value).map_or(dims, |(dims, _)| dims);
            (value, axes.with_rows_apart(held))
        });
        let apart = rows.collect();
        let cats = steps
            .iter()
            .filter(|step| module[step.op].target == ops::CAT);
        let stored = cats.filter(|step| module[step.results[0]].users == [end]);
        let pieces = stored.flat_map(|step| &step.operands);
        let pieces = pieces.filter_map(|piece| piece.from.made()).collect();
        if let Some(matrix_op) = &matrix_op {
            put_matrix_op_first(&mut steps, matrix_op.op);
        }
        let mut kernel = Self {
            module,
            dtypes,
            widths,
            inputs,
            steps,
            results,
            stored_apart,
            loads,
            dims,
            split,
            apart,
            pieces,
            reads,
            axes,
            shape,
            matrix_op,
            longest_runs: vec![],
            input_runs: vec![],
            result_tables: vec![],
            input_tables: vec![],
        };
        kernel.merge_loads();
        kernel.hold_folds()?;
        Ok(kernel)
    }

    /// The elements of each dim of the loop in a tile that has so many of each axis.
    pub fn sizes(&self, tile: &[i64]) -> Vec<i64> {
        let size = |dim: &Vec<usize>| dim.iter().map(|&axis| tile[axis]).product();
        self.shape.iter().map(size).collect()
    }

    /// The dims of the tile of a computed value.
    pub fn tile_dims(&self, value: ValueId) -> &Dims {
        let split = self.split.get(&value);
        split.map_or(&self.dims[&value], |(dims, _)| dims)
    }

    /// The elements of each.
    pub fn tile_shape(&self, value: ValueId) -> &[i64] {
        let split = self.split.get(&value);
        split.map_or(self.module.shape(value), |(_, shape)| shape)
    }

    /// The axes of the batch that the matrix op's weight repeats, such as the heads that
    /// share a key.
    pub fn repeated(&self) -> Vec<usize> {
        let matrix_op = self.matrix_op.as_ref();
        let matrix_op = matrix_op.and_then(|own| self.steps.iter().find(|step| step.op == own.op));
        let Some(weight) = matrix_op.and_then(|matrix_op| matrix_op.operands.get(1)) else {
            return vec![];
        };
        let held: Vec<usize> = self.axes.of(&weight.access.factors().concat()).collect();
        let batch = &weight.dims[..weight.dims.len().max(2) - 2];
        let read = self.axes.of(&batch.concat()).collect::<Vec<_>>();
        read.into_iter()
            .filter(|axis| !held.contains(axis))
            .collect()
    }

    /// The dtype a value is stored in.
    pub fn stored(&self, value: ValueId) -> Result<Dtype, Refusal> {
        self.stored_as(&self.module[value].typ)
    }
    /// The dtype a tensor of this type is stored in.
    pub fn stored_as(&self, typ: &Type) -> Result<Dtype, Refusal> {
        let name = typ.dtype().map_or("", |dtype| &dtype.0);
        let bits = self.widths.of(typ) as u8;
        Dtype::new(name, bits).ok_or_else(|| Refusal::unbuilt("a dtype with a longer name"))
    }
    /// The dtype PyTorch computes a value in.
    pub fn held(&self, value: ValueId) -> &'a str {
        let own = self.module[value].typ.dtype().map_or("", |dtype| &dtype.0);
        let told = self.dtypes.get(&self.module[value].name);
        told.map_or(own, |dtype| dtype)
    }

    /// Two loads that bring the same elements along the same loops are one, in
    /// whatever shape the ops read them.
    fn merge_loads(&mut self) {
        let mut first: Vec<usize> = vec![];
        for (nth, load) in self.loads.iter().enumerate() {
            let axes = |load: &Load| -> Vec<usize> {
                let factors = load.access.factors().concat();
                self.axes.of(&factors).collect()
            };
            let same = self.loads[..nth].iter().position(|other| {
                let is_same = other.input == load.input && other.access.brings(&load.access);
                let is_all = other.reach.is_none() && load.reach.is_none();
                is_same && is_all && axes(other) == axes(load)
            });
            first.push(same.unwrap_or(nth));
        }
        let operands = self.steps.iter_mut().flat_map(|step| &mut step.operands);
        for operand in operands.chain(&mut self.results) {
            if let From::Load(load) = &mut operand.from {
                *load = first[*load];
            }
        }
    }

    /// The axis that one is a part of, or it itself.
    fn root(&self, axis: usize) -> usize {
        self.axes.axes[axis].part_of.map_or(axis, |(of, _)| of)
    }

    /// No tile cuts a loop that one operand of an op is folded over and that
    /// another one follows.
    fn hold_folds(&mut self) -> Result<(), Refusal> {
        let mut folded: IdMap<ValueId, HashSet<usize>> = IdMap::default();
        for step in &self.steps {
            let (mut ended, mut followed) = (HashSet::new(), HashSet::new());
            for operand in &step.operands {
                ended.extend(operand.from.made().iter().flat_map(|made| &folded[made]));
                followed.extend(
                    self.axes
                        .of(&operand.dims.concat())
                        .map(|axis| self.root(axis)),
                );
            }
            for &axis in ended.intersection(&followed) {
                self.axes.axes[axis].whole = true;
            }
            if let Some(fold) = self.module.fold_of(step.op).map_err(invalid)? {
                let dims = fold.dims.iter().map(|&dim| &step.operands[0].dims[dim]);
                let axes: Vec<usize> = dims.flat_map(|dim| self.axes.of(dim)).collect();
                for axis in axes {
                    ended.insert(self.root(axis));
                }
            }
            for &result in &step.results {
                folded.insert(result, ended.clone());
            }
        }
        Ok(())
    }
}

/// Has what a matrix op's operands are made from run first, then the matrix op. The rest runs
/// beside it or behind it.
fn put_matrix_op_first(steps: &mut Vec<Step>, matrix_op: OpId) {
    let Some(own) = steps.iter().position(|step| step.op == matrix_op) else {
        return;
    };
    let mut needed = IdSet::default();
    let mut is_ahead = vec![false; steps.len()];
    for (nth, step) in steps.iter().enumerate().take(own + 1).rev() {
        is_ahead[nth] = nth == own || step.results.iter().any(|value| needed.contains(value));
        if is_ahead[nth] {
            needed.extend(
                step.operands
                    .iter()
                    .filter_map(|operand| operand.from.made()),
            );
        }
    }
    let mut ahead = is_ahead.into_iter();
    let all = steps.drain(..);
    let (first, behind): (Vec<_>, Vec<_>) = all.partition(|_| ahead.next() == Some(true));
    steps.extend(first.into_iter().chain(behind));
}

/// Whether nothing in the kernel reads what an op gives.
fn is_result(module: &Module, op: OpId) -> bool {
    let users = module[op].results.iter().flat_map(|&v| &module[v].users);
    users.copied().all(|user| module[user].target == ops::YIELD)
}

/// The dims of the largest value that lies in a tile, which give the loops.
fn loops_of(module: &Module, steps: &[Step], dims: &IdMap<ValueId, Dims>) -> Dims {
    let mut largest = (0, vec![]);
    for step in steps
        .iter()
        .filter(|step| module[step.op].target != ops::CAT)
    {
        let read = step.operands.iter();
        let read = read.map(|operand| (operand.value, operand.dims.clone()));
        let made = step.results.iter();
        let made = made.map(|&value| (value, dims[&value].clone()));
        for (value, dims) in read.chain(made) {
            let size: i64 = module.shape(value).iter().product();
            if size > largest.0 && !module[step.op].is_table(value) {
                largest = (size, dims);
            }
        }
    }
    largest.1
}

/// Has the values of several chains of ops, which share no dim or only some, follow the
/// loops too if they have as many elements in each dim.
fn join_chains(
    module: &Module,
    mut factors: Factors,
    steps: &[Step],
    dims: &IdMap<ValueId, Dims>,
    loops: &Dims,
) -> Factors {
    let sizes = |factors: &Factors, dims: &Dims| -> Vec<i64> {
        let sizes = dims.iter().map(|dim| {
            let axes = factors.axes(dim).into_iter();
            axes.map(|axis| factors.length(axis)).product()
        });
        sizes.collect()
    };
    for value in steps.iter().flat_map(|step| &step.results) {
        let own = &dims[value];
        if module.shape(*value).len() != loops.len()
            || sizes(&factors, own) != sizes(&factors, loops)
        {
            continue;
        }
        let mut dims_beside = own.iter().zip(loops);
        if dims_beside.all(|(dim, of)| factors.axes(dim) == factors.axes(of)) {
            // A join would change nothing.
            continue;
        }
        let mut joined = factors.clone();
        for (dim, of) in own.iter().zip(loops) {
            joined.join(dim, of);
        }
        let is_apart = |dims: &Dims| !joined.is_diagonal(dims) || factors.is_diagonal(dims);
        if dims.values().all(is_apart) {
            factors = joined;
        }
    }
    factors
}

/// Has two loads of an input follow the same loops where they take the same dims
/// of it, but for one that is read in another order, as in `x + x.t()`.
fn share_loops(mut factors: Factors, loads: &[Load], all: &[&Dims]) -> Factors {
    for (nth, load) in loads.iter().enumerate() {
        for other in loads[..nth]
            .iter()
            .filter(|other| other.input == load.input)
        {
            let mut joined = factors.clone();
            let runs = other.access.dims.iter().flatten();
            for run in load.access.dims.iter().flatten() {
                let is_same = |other: &&Run| (other.count, other.stride) == (run.count, run.stride);
                if let Some(other) = runs.clone().find(is_same).filter(|run| run.stride > 0) {
                    joined.join(&[run.factor], &[other.factor]);
                }
            }
            if !all
                .iter()
                .any(|dims| joined.is_diagonal(dims) && !factors.is_diagonal(dims))
            {
                factors = joined;
            }
        }
    }
    factors
}

/// Has every tile hold whole vectors of the last dim.
fn keep_vectors(axes: &mut Axes, dims: &Dims, lanes: i64) {
    let row: Vec<usize> = dims.last().map_or(vec![], |row| axes.of(row).collect());
    if let [outer, inner @ ..] = &row[..] {
        let held: i64 = inner.iter().map(|&axis| axes.axes[axis].length).product();
        let step = lanes / gcd(lanes, held);
        axes.axes[*outer].step = step;
        if let Some((whole, _)) = axes.axes[*outer].part_of {
            axes.axes[whole].step = step;
        }
    }
}

/// Reads the region.
struct Reader<'a> {
    module: &'a Module,
    units: &'a dyn Units,
    matrix_op: Option<MatrixOp>,
    inside: IdSet<OpId>,
    /// The casts that make a result of the kernel or a piece of a cat, and so
    /// run in the pass that writes it.
    own_casts: IdSet<OpId>,
    factors: Factors,
    inputs: Vec<ValueId>,
    loads: Vec<Load>,
    /// Of the values that steps compute and of what is moved from them.
    dims: IdMap<ValueId, Dims>,
    made: IdSet<ValueId>,
    reads: IdMap<ValueId, usize>,
}

/// Where a value comes from.
struct Source {
    /// What a step makes or the kernel is given.
    from: ValueId,
    is_made: bool,
    /// Where its elements lie there, and the casts and the expand behind that.
    access: Access,
    casts: Vec<OpId>,
    expand: Option<OpId>,
}

impl<'a> Reader<'a> {
    fn new(module: &'a Module, kernel: OpId, units: &'a dyn Units) -> Self {
        let region = &module[module[kernel].regions[0]].operations;
        Self {
            module,
            units,
            matrix_op: None,
            inside: region.iter().copied().collect(),
            own_casts: IdSet::default(),
            factors: Factors::default(),
            inputs: vec![],
            loads: vec![],
            dims: IdMap::default(),
            made: IdSet::default(),
            reads: IdMap::default(),
        }
    }

    /// The op of the kernel that makes a value.
    fn maker(&self, value: ValueId) -> Option<OpId> {
        let maker = self.module.maker(value);
        maker.filter(|op| self.inside.contains(op))
    }
    fn move_of(&self, op: OpId) -> Result<Option<Move>, Refusal> {
        self.module.move_of(&self.module[op]).map_err(invalid)
    }

    /// Notes the cast that makes a value, but for moves.
    fn claim_cast(&mut self, mut value: ValueId) -> Result<(), Refusal> {
        while let Some(op) = self.maker(value) {
            if self.move_of(op)?.is_none() {
                if self.module[op].target == ops::CAST {
                    self.own_casts.insert(op);
                }
                break;
            }
            value = self.module[op].all_input_values()[0];
        }
        Ok(())
    }

    /// Notes the casts to fewer bits of a computed value that nothing else reads:
    /// its tile is the smaller one.
    fn claim_narrowing(&mut self, body: &[OpId], widths: &Widths) -> Result<(), Refusal> {
        for &op in body
            .iter()
            .filter(|&&op| self.module[op].target == ops::CAST)
        {
            let (source, result) = (
                self.module[op].all_input_values()[0],
                self.module[op].results[0],
            );
            let bits = |value: ValueId| widths.of(&self.module[value].typ);
            let maker = self
                .maker(source)
                .filter(|&op| self.module[op].target != ops::CAST);
            let is_computed = maker.map(|op| self.move_of(op)).transpose()? == Some(None);
            let is_only = self.module[source].users == [op];
            if is_computed && is_only && bits(result) < bits(source) {
                self.own_casts.insert(op);
            }
        }
        Ok(())
    }

    /// Whether an op runs in the pass that makes its result, and not in one that
    /// reads it.
    fn is_step(&self, op: OpId) -> Result<bool, Refusal> {
        if self.module[op].target == ops::PAD && self.units.pads_on_chip() {
            let mut value = self.module[op].all_input_values()[0];
            while let Some(maker) = self.maker(value) {
                if self.made.contains(&value) {
                    return Ok(self.move_of(op)? != Some(Move::View));
                }
                value = self.module[maker].all_input_values()[0];
            }
            return Ok(false);
        }
        let waits = self.module[op].target == ops::CAST && !self.own_casts.contains(&op);
        Ok(!waits && self.move_of(op)?.is_none())
    }

    fn step(&mut self, op: OpId) -> Result<Step, Refusal> {
        let is_fed = self.units.feeds_matrix_op(self.module, op);
        let mut operands = vec![];
        for (name, value) in self.module[op].named_values() {
            operands.push(match is_fed {
                true => self.matrix_operand(op, name, value)?,
                false => self.operand(Some(op), value)?,
            });
        }
        let made: HashSet<_> = operands
            .iter()
            .filter_map(|read| read.from.made())
            .collect();
        for value in made {
            *self.reads.entry(value).or_default() += 1;
        }
        let dims: Vec<_> = operands
            .iter()
            .map(|operand| operand.dims.clone())
            .collect();
        self.make(op, &dims)?;
        if self.units.is_matrix_op(self.module, op) {
            let result = &self.dims[&self.module[op].results[0]];
            self.matrix_op = Some(MatrixOp::of(self.module, op, &dims, result)?);
        }
        if let Some(taps) = self.module.taps(op).map_err(invalid)? {
            self.reach(op, taps, &mut operands)?;
        }
        let results = self.module[op].results.clone();
        let is_made = |piece: &Operand| piece.from.made().is_some();
        let is_cat = self.module[op].target == ops::CAT && !is_result(self.module, op);
        if is_cat && operands.iter().any(is_made) {
            // A pass writes all of a piece into the tile of the cat.
            let joined: i64 = self.module[op].arg("dim").map_err(invalid)?;
            let joined = joined.rem_euclid(dims[0].len() as i64) as usize;
            for dims in dims.iter().chain([&self.dims[&results[0]]]) {
                self.factors.keep_whole(&dims[joined]);
            }
        }
        self.made.extend(&results);
        Ok(Step {
            op,
            operands,
            results,
        })
    }

    /// Has the image of a window, and the scales of its blocks, follow the loops of
    /// what the windows give, if a load brings it as it lies. Else its rows stay whole,
    /// unless it is a conv's and no two windows share one, and so do its columns.
    fn reach(&mut self, op: OpId, taps: Taps, operands: &mut [Operand]) -> Result<(), Refusal> {
        let operation = &self.module[op];
        let [image, _] = self.module.images(op).map_err(invalid)?;
        let is_even = taps.cuts_evenly(image);
        let is_plain = taps.stride == [1; 2] || matches!(operands[0].from, From::Made(_));
        if is_even == [true; 2] && is_plain && operation.target.is_matrix() {
            return Ok(());
        }
        if self.units.pads_image(self.module, op) {
            let From::Load(_) = operands[0].from else {
                return Err(Refusal::limit("a computed image that its unit pads"));
            };
            let all = self.dims[&operation.results[0]].concat();
            self.factors.keep_whole(&all);
            return Ok(());
        }
        let names = operation.named_values();
        // What stands outside the image.
        let fill = match operation.target.schema().pool.map(|pool| pool.how) {
            Some(Join::Max) => f64::NEG_INFINITY,
            _ => {
                let code = names.iter().find(|(name, _)| *name == "input_code");
                match code.map(|&(_, code)| self.module.contents(code)) {
                    Some(Some(Contents::ZeroAt(zero))) => zero as f64,
                    None => 0.,
                    _ if taps.padding == [0; 2] => 0.,
                    _ => return Err(Refusal::unbuilt("an image of codes with none known for 0")),
                }
            }
        };
        let fills = names.iter().enumerate().filter_map(|(nth, (name, _))| {
            let is_scale = *name == "input_scale";
            (is_scale || nth == 0).then_some((nth, if is_scale { 1. } else { fill }))
        });
        let fills: Vec<(usize, f64)> = fills.collect();
        let orders = self.module.image_orders(op).map_err(invalid)?;
        let [read, given] = orders.expect("an op with a window");
        let made = &self.dims[&operation.results[0]];
        let made = sides(&given, made.len())
            .map_err(invalid)?
            .map(|dim| made[dim].clone());
        // An adaptive pool names the size of its whole result.
        let is_adaptive = operation.target.schema().position("output_size").is_some();
        let is_plain = |&(nth, fill): &(usize, f64)| {
            let From::Load(load) = operands[nth].from else {
                return false;
            };
            let Copy {
                moves, regrouped, ..
            } = &self.loads[load].copy;
            // It can pad the channels too.
            let mut outside = moves.pad.iter().map(|pad| pad.fill);
            let is_alike = outside.all(|own| own == fill);
            is_alike && regrouped.is_none()
        };
        // An op pads its image and the scales itself, or neither.
        if is_adaptive || !fills.iter().all(is_plain) {
            // The side that the windows of a conv do not share follows the loops of what they
            // give (`relate`), that of a pool none.
            let is_cut = |side: usize| is_even[side] && operation.target.is_matrix();
            for side in [0, 1].into_iter().filter(|&side| !is_cut(side)) {
                self.factors.keep_whole(&made[side]);
            }
            return Ok(());
        }
        for (nth, fill) in fills {
            let image = &mut operands[nth];
            let From::Load(load) = image.from else {
                unreachable!("asked above");
            };
            let dims = sides(&read, image.dims.len()).map_err(invalid)?;
            self.loads[load].reach = Some(Reach {
                taps,
                fill,
                dims,
                made: made.clone(),
            });
            for (dim, made) in dims.into_iter().zip(&made) {
                image.dims[dim] = made.clone();
            }
        }
        Ok(())
    }

    /// Notes the dims of what an op gives.
    fn make(&mut self, op: OpId, operands: &[Dims]) -> Result<(), Refusal> {
        let made = relate(self.module, op, operands, &mut self.factors).map_err(invalid)?;
        for (&result, dims) in self.module[op].results.iter().zip(&made) {
            let sizes = dims.iter().map(|dim| self.factors.elements(dim));
            if !sizes.eq(self.module.shape(result).iter().copied()) {
                let name = &self.module[op].name;
                return Err(Refusal::invalid(format!(
                    "{name} has another shape than its result"
                )));
            }
        }
        self.dims
            .extend(self.module[op].results.iter().copied().zip(made));
        Ok(())
    }

    /// Whether an op reads its operand by windows, a conv or a pool.
    fn reads_windows(&self, op: OpId) -> Result<bool, Refusal> {
        let orders = self.module.image_orders(op).map_err(invalid)?;
        Ok(orders.is_some())
    }

    /// Notes the load of what is moved so from an input, and gives what it brings. A
    /// fetch repeats whole vectors; what it cannot, the load does, and all for a window.
    fn load(
        &mut self,
        reader: Option<OpId>,
        input: usize,
        from: ValueId,
        access: &Access,
    ) -> Result<Access, Refusal> {
        let shape = self.module.shape(from);
        let all = match reader {
            Some(op) if self.reads_windows(op)? => Some(access.load(shape)?),
            _ => access
                .repeats_short_runs(self.units.lanes())
                .then(|| access.load(shape).ok())
                .flatten(),
        };
        let (brought, copy) = match all {
            Some(copy) => (access.clone(), copy),
            None => {
                let once = access.once();
                let copy = once.load(shape)?;
                (once, copy)
            }
        };
        self.loads.push(Load {
            input,
            access: brought.clone(),
            copy,
            apart: vec![],
            reach: None,
        });
        Ok(brought)
    }

    /// An operand of the matrix op. A tile has one element of a GEMM's batch, or one image
    /// of a conv, so nothing is repeated along these; what else is, the load does.
    fn matrix_operand(&mut self, op: OpId, name: &str, value: ValueId) -> Result<Operand, Refusal> {
        let module = self.module;
        let source = self.trace(value)?;
        let shape = module.shape(value);
        // The instruction of a matrix op holds its tables alone: the scale of a single block
        // is a tile. That of an op that decodes the weight holds a number, too, as long as
        // the op reads no more of it.
        let is_held = match module[op].target.is_matrix() {
            true => ops::is_table(name),
            false => module.is_constant(op, source.from) && module.is_constant(op, value),
        };
        if !source.is_made && is_held {
            return self.operand(Some(op), value);
        }
        if !source.is_made && ops::OUTLIERS.contains(&name) {
            return Ok(Operand {
                value,
                from: From::Outliers(self.input(source.from)),
                dims: source.access.factors(),
                access: source.access,
                taken: None,
                casts: vec![],
                expand: None,
            });
        }
        let batch = match self.reads_windows(op)? {
            true => usize::from(matches!(name, "input" | "input_scale")),
            false => shape.len().max(2) - 2,
        };
        let access = source.access.once_ahead_of(batch);
        if source.is_made {
            if !access.repeats_nothing() {
                return Err(Refusal::unbuilt(
                    "a computed operand of a matrix op that is repeated",
                ));
            }
            let own = self.made_operand(value, source)?;
            return Ok(Operand { access, ..own });
        }
        let input = self.input(source.from);
        self.loads.push(Load {
            input,
            copy: access.load(module.shape(source.from))?,
            access: access.clone(),
            apart: vec![],
            reach: None,
        });
        Ok(Operand {
            value,
            from: From::Load(self.loads.len() - 1),
            dims: source.access.factors(),
            access: access.in_tile(),
            taken: None,
            casts: source.casts,
            expand: None,
        })
    }

    /// The number of an input of the kernel.
    fn input(&mut self, value: ValueId) -> usize {
        let known = self.inputs.iter().position(|&input| input == value);
        known.unwrap_or_else(|| {
            self.inputs.push(value);
            self.inputs.len() - 1
        })
    }

    /// Follows a value up to what a step makes or the kernel is given.
    fn trace(&mut self, value: ValueId) -> Result<Source, Refusal> {
        let (mut from, mut path) = (value, vec![]);
        while let Some(op) = self.maker(from).filter(|_| !self.made.contains(&from)) {
            path.push(op);
            from = self.module[op].all_input_values()[0];
        }
        let is_made = self.made.contains(&from);
        let mut access = Access::whole(self.module.shape(from), &mut self.factors);
        let (mut casts, mut expand) = (vec![], None);
        for op in path.into_iter().rev() {
            let result = self.module[op].results[0];
            match self.move_of(op)? {
                Some(what) => {
                    let shape = self.module.shape(result);
                    expand = expand.or((what == Move::Expand).then_some(op));
                    access = access.then(&what, shape, &mut self.factors)?;
                }
                None => casts.push(op),
            }
            if is_made && !self.dims.contains_key(&result) {
                let source = self.module[op].all_input_values()[0];
                let dims = self.dims[&source].clone();
                self.make(op, &[dims])?;
            }
        }
        Ok(Source {
            from,
            is_made,
            access,
            casts,
            expand,
        })
    }

    /// What is moved so from a computed value.
    fn made_operand(&mut self, value: ValueId, source: Source) -> Result<Operand, Refusal> {
        let Source {
            from,
            access,
            casts,
            expand,
            ..
        } = source;
        let dims = self.dims[&value].clone();
        for (run, dim) in access.factors().iter().zip(&dims) {
            self.factors.join(run, dim);
        }
        Ok(Operand {
            value,
            from: From::Made(from),
            taken: None,
            access,
            casts,
            expand,
            dims,
        })
    }

    /// What an op reads, or a result of the kernel.
    fn operand(&mut self, reader: Option<OpId>, value: ValueId) -> Result<Operand, Refusal> {
        let source = self.trace(value)?;
        if source.is_made {
            return self.made_operand(value, source);
        }
        let Source {
            from,
            mut access,
            casts,
            mut expand,
            ..
        } = source;
        let input = self.input(from);
        // An instruction holds a number, which can be repeated, but no padding around it.
        let is_constant = |op| self.module.is_constant(op, from) && !access.pads();
        let is_constant = reader.is_some_and(is_constant);
        let place = match is_constant {
            true => From::Constant(input),
            false => {
                let brought = self.load(reader, input, from, &access)?;
                if !brought.repeats_nothing() {
                    (access, expand) = (access.in_tile(), None);
                }
                From::Load(self.loads.len() - 1)
            }
        };
        Ok(Operand {
            value,
            from: place,
            dims: access.factors(),
            access,
            taken: None,
            casts,
            expand,
        })
    }
}
