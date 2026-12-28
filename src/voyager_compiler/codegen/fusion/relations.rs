//! What the ops of a kernel say of its loops: which dims are the same, which value
//! sets the loop, and which dims an op needs apart.
use super::loops::Loops;
use super::{Check, Refusal};
use crate::codegen::axes::{relate, Dims, Factor, Factors};
use crate::codegen::ir::module::{Module, OpId, RegionId, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views::Move;
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};

type Result<T> = std::result::Result<T, Refusal>;

/// The ops that work on whole rows and give a value of the same shape.
pub const NORMS: [Target; 5] = [
    ops::SOFTMAX,
    ops::SOFTMAX_,
    ops::LOG_SOFTMAX_,
    ops::LAYER_NORM,
    ops::RMS_NORM,
];
/// The ops that quantize blocks, each with a scale it computes.
pub const BLOCK_QUANTIZES: [Target; 3] = [
    ops::QUANTIZE_MX,
    ops::QUANTIZE_MX_OUTLIER,
    ops::QUANTIZE_AFFINE,
];

pub struct Relations<'a> {
    module: &'a Module,
    /// The kernel's.
    body: RegionId,
    pub factors: Factors,
    /// By op, the dims of each value it names, as it reads it: every read of an input
    /// has its own, so that a kernel can read it in two orders.
    pub operands: HashMap<OpId, Vec<Dims>>,
    /// Those of what the ops make.
    pub made: HashMap<ValueId, Dims>,
    /// A dim, and one that takes its place: a slice of it, a piece of a cat, what a pad
    /// is put around, the windows of a pool.
    parts: Vec<(Vec<Factor>, Vec<Factor>)>,
    /// What views give whose dims do not nest, and what is made of it, if only ops read it
    /// that take each element alone: these go on in the dims ahead of the view.
    alone: HashSet<ValueId>,
    /// Whether what a view gives of an input has dims of its own: the view stays outside.
    views_apart: bool,
}

impl<'a> Relations<'a> {
    /// The dims of an input are those of its views, so that all that read it can share a load,
    /// unless two views cut a dim of the kernel in ways that do not nest, as 3 x 4 and 4 x 3,
    /// or give one dim to two of the kernel's, as `y` and `y.t()`.
    pub fn read(module: &'a Module, body: RegionId) -> Result<Self> {
        let joined = Self::read_views(module, body, false)?;
        let relations = match joined.has_clash()? || joined.diagonal().is_some() {
            true => Self::read_views(module, body, true)?,
            false => joined,
        };
        if let Some(value) = relations.diagonal() {
            let detail = format!("{} is read in two orders", module[value].name);
            return Err(Refusal::new(Check::IterationSpace, detail));
        }
        Ok(relations)
    }

    fn read_views(module: &'a Module, body: RegionId, views_apart: bool) -> Result<Self> {
        let mut relations = Self {
            module,
            body,
            factors: Factors::default(),
            operands: HashMap::new(),
            made: HashMap::new(),
            parts: vec![],
            alone: HashSet::new(),
            views_apart,
        };
        for &op in &module[body].operations {
            relations.read_op(op)?;
        }
        relations.join_reads();
        Ok(relations)
    }

    /// A value whose dims follow one axis twice, as `y` in `y + y.t()` if the kernel
    /// computes it.
    fn diagonal(&self) -> Option<ValueId> {
        let operations = self.module[self.body].operations.iter();
        let mut made = operations.flat_map(|&op| &self.module[op].results);
        let value = made.find(|value| self.factors.is_diagonal(&self.made[value]));
        value.copied()
    }

    /// Whether a pointwise op reads a dim whole that is cut in another way than its own.
    fn has_clash(&self) -> Result<bool> {
        for &op in &self.module[self.body].operations {
            let Some(result) = self.module[op].results.first() else {
                continue;
            };
            if !self.module.is_pointwise(op) || !self.relates(op)? {
                continue;
            }
            let size = |dim: &Vec<Factor>| -> i64 {
                let axes = self.factors.axes(dim).into_iter();
                axes.map(|axis| self.factors.length(axis)).product()
            };
            let made = &self.made[result];
            for read in &self.operands[&op] {
                let mut pairs = read.iter().rev().zip(made.iter().rev());
                let clash = pairs.any(|(read, made)| {
                    size(read) == size(made) && self.factors.axes(read) != self.factors.axes(made)
                });
                if clash {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn read_op(&mut self, op: OpId) -> Result<()> {
        let module = self.module;
        let operation = &module[op];
        let read = operation.named_values().into_iter().map(|(_, value)| {
            let made = self.made.get(&value).cloned();
            made.unwrap_or_else(|| self.factors.dims(module.shape(value)))
        });
        let operands: Vec<Dims> = read.collect();
        let made = match module.move_of(operation)? {
            Some(Move::View) => {
                let made = self.factors.dims(module.shape(operation.results[0]));
                let mut joined = self.factors.clone();
                if self.views_apart && self.is_loaded(op)? {
                    vec![made]
                } else if joined.join(&operands[0].concat(), &made.concat()) {
                    self.factors = joined;
                    vec![made]
                } else if self.is_taken_alone(operation.results[0])? {
                    self.alone.insert(operation.results[0]);
                    vec![operands[0].clone()]
                } else {
                    // It stays in the kernel.
                    vec![made]
                }
            }
            None if operation.target != ops::YIELD && self.takes_alone(op) => {
                self.alone.extend(&operation.results);
                let read = operation.named_values().into_iter().zip(&operands);
                let mut read = read.filter(|((_, value), _)| self.alone.contains(value));
                let (_, dims) = read.next().expect("it takes one of them");
                vec![dims.clone(); operation.results.len()]
            }
            None if !self.relates(op)? => {
                let results = operation.results.iter();
                results
                    .map(|&value| self.factors.dims(module.shape(value)))
                    .collect()
            }
            _ => relate(module, op, &operands, &mut self.factors)?,
        };
        if operation.target.is_pool()
            || [ops::SLICE, ops::PAD, ops::CAT].contains(&operation.target)
        {
            for piece in &operands {
                self.parts
                    .extend(piece.iter().cloned().zip(made[0].iter().cloned()));
            }
        }
        self.operands.insert(op, operands);
        self.made
            .extend(operation.results.iter().copied().zip(made));
        Ok(())
    }

    /// Whether an op makes something of a value that is taken alone.
    fn takes_alone(&self, op: OpId) -> bool {
        let read = self.module[op].all_input_values();
        read.iter().any(|value| self.alone.contains(value))
    }

    /// Whether each element of a value is taken alone, by all that the kernel makes of it.
    fn is_taken_alone(&self, value: ValueId) -> Result<bool> {
        let module = self.module;
        for &reader in &module[value].users {
            let operation = &module[reader];
            if operation.target == ops::YIELD {
                continue;
            }
            let named = operation.named_values().into_iter();
            let mut others = named.filter(|&(_, other)| other != value);
            let is_alone = module.is_pointwise(reader)
                && !matches!(operation.arg::<Option<ValueId>>("seed"), Ok(Some(_)))
                && !matches!(operation.arg::<Option<Vec<i64>>>("axes"), Ok(Some(_)))
                && others.all(|(_, other)| module.is_constant(reader, other));
            if !is_alone || !self.is_taken_alone(operation.results[0])? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Whether the dims of what an op gives are those of what it reads. The operands
    /// and the result of a matrix op have shapes of their own (7.7), and the lists of
    /// a sparse matrix have none of its dims.
    fn relates(&self, op: OpId) -> Result<bool> {
        let target = self.module[op].target;
        Ok(self.module.is_pointwise(op)
            || target == ops::CAT
            || NORMS.contains(&target)
            || target != ops::QUANTIZE_MX_OUTLIER && BLOCK_QUANTIZES.contains(&target)
            || self.module.move_of(&self.module[op])?.is_some()
            || self.module.fold_of(op)?.is_some()
            || target.is_pool())
    }

    /// Has the reads of an input follow the same loops where they can.
    fn join_reads(&mut self) {
        let mut reads: IndexMap<ValueId, Vec<&Dims>> = IndexMap::new();
        for &op in &self.module[self.body].operations {
            let read = self.values_of(op).into_iter();
            for (dims, value) in read.filter(|(_, value)| !self.made.contains_key(value)) {
                reads.entry(value).or_default().push(dims);
            }
        }
        let mut factors = self.factors.clone();
        for reads in reads.values() {
            for other in &reads[1..] {
                let mut joined = factors.clone();
                for (one, other) in reads[0].iter().zip(*other) {
                    joined.join(one, other);
                }
                let mut all = self.operands.values().flatten().chain(self.made.values());
                if !all.any(|dims| joined.is_diagonal(dims)) {
                    factors = joined;
                }
            }
        }
        self.factors = factors;
    }

    /// The values an op names and those it makes, with their dims, but for tables.
    pub fn values_of(&self, op: OpId) -> Vec<(&Dims, ValueId)> {
        let operation = &self.module[op];
        let named = operation.named_values().into_iter().map(|(_, value)| value);
        let read = self.operands[&op].iter().zip(named);
        let made = operation
            .results
            .iter()
            .map(|value| (&self.made[value], *value));
        read.chain(made)
            .filter(|(_, value)| !operation.is_table(*value))
            .collect()
    }

    /// The loops, in the order of the value that sets them.
    pub fn loops(&self) -> Result<Loops> {
        let module = self.module;
        let ops = &module[self.body].operations;
        // Behind it come the operands of the matrix op, then all others, the last
        // ones first.
        let mut values = vec![self.root()?];
        let is_matrix_op = |op: &OpId| module[*op].target.is_matrix();
        for op in ops.iter().filter(|op| is_matrix_op(op)) {
            values.extend(self.operands[op].iter().cloned());
        }
        let mut computing = vec![];
        for &op in ops {
            if !self.is_loaded(op)? {
                computing.push(op);
            }
        }
        for &op in computing.iter().rev() {
            let own = self.values_of(op).into_iter().rev();
            values.extend(own.map(|(dims, _)| dims.clone()));
        }
        let mut loops = Loops::new(self.factors.clone(), &values, &self.parts);
        let has_window = |&op: &OpId| matches!(module.taps(op), Ok(Some(_)));
        if !ops.iter().any(|op| is_matrix_op(op) || has_window(op)) {
            // These have dims of their own, next to which all others lie.
            loops.drop_single();
        }

        // Two axes that lie side by side in a dim are one loop, unless a value has them
        // in another order, or an op repeats an operand along one of them alone.
        let mut rows: Vec<Vec<Factor>> = vec![];
        let mut repeated: Vec<Vec<Factor>> = vec![];
        for &op in ops {
            let own = self.values_of(op).into_iter();
            let own: Vec<_> = own
                .map(|(dims, _)| self.factors.axes(&dims.concat()))
                .collect();
            let repeats = matches!(module.move_of(&module[op])?, Some(Move::Expand));
            if repeats || module.is_pointwise(op) {
                let all = own.last().cloned().unwrap_or_default().into_iter();
                let missing = |row: &Vec<Factor>| {
                    let missing = all.clone().filter(|axis| !row.contains(axis));
                    missing.collect::<Vec<_>>()
                };
                repeated.extend(own.iter().map(missing));
            }
            if computing.contains(&op) {
                rows.extend(own);
            }
        }
        loops.cut(|outer, inner| {
            let parts_row = |row: &Vec<Factor>| {
                let place = |axis| row.iter().position(|&other| other == axis);
                let places = place(outer).zip(place(inner));
                places.is_some_and(|(outer, inner)| inner != outer + 1)
            };
            let parts_dim = |axes: &Vec<Factor>| axes.contains(&outer) != axes.contains(&inner);
            rows.iter().any(parts_row) || repeated.iter().any(parts_dim)
        });
        Ok(loops)
    }

    /// The dims that set the loop (7.1): those of the matrix op, or of a norm or pool
    /// that opens the kernel; else of the largest value it ends in, which is a result
    /// or what a reduction or a block quantize reads.
    fn root(&self) -> Result<Dims> {
        let module = self.module;
        let mut computing = vec![];
        for &op in &module[self.body].operations {
            if module.move_of(&module[op])?.is_none() && module[op].target != ops::CAT {
                computing.push(op);
            }
        }
        let matrix_op = computing.iter().find(|&&op| module[op].target.is_matrix());
        let opens = computing.first().filter(|&&op| {
            NORMS.contains(&module[op].target) || matches!(module.taps(op), Ok(Some(_)))
        });
        if let Some(op) = matrix_op.or(opens) {
            return Ok(self.made[&module[*op].results[0]].clone());
        }
        let mut largest = (0, &vec![]);
        for &op in &computing {
            let ends = match module[op].target {
                ops::YIELD => self.operands[&op].len(),
                target => {
                    let is_end = BLOCK_QUANTIZES.contains(&target) || module.fold_of(op)?.is_some();
                    usize::from(is_end)
                }
            };
            let named = module[op]
                .named_values()
                .into_iter()
                .zip(&self.operands[&op]);
            for ((_, value), dims) in named.take(ends) {
                let elements = module.shape(value).iter().product();
                if elements > largest.0 {
                    largest = (elements, dims);
                }
            }
        }
        Ok(largest.1.clone())
    }

    /// Whether an op moves what comes from inputs. What it moves has a shape of its
    /// own.
    fn is_loaded(&self, op: OpId) -> Result<bool> {
        let module = self.module;
        let mut loaded = module[op].target == ops::CAT || module.move_of(&module[op])?.is_some();
        for value in module[op].all_input_values() {
            let maker = module
                .maker(value)
                .filter(|&op| module[op].parent == self.body);
            loaded = loaded && maker.map_or(Ok(true), |maker| self.is_loaded(maker))?;
        }
        Ok(loaded)
    }

    /// The dims of its first operand that an op is told by their numbers.
    pub fn dims_told(&self, op: OpId) -> Result<Vec<usize>> {
        let module = self.module;
        let operation = &module[op];
        let rank = self.operands[&op].first().map_or(0, Vec::len);
        let place = |dim: i64| dim.rem_euclid(rank.max(1) as i64) as usize;
        if let Some(fold) = module.fold_of(op)? {
            return Ok(fold.dims);
        }
        let dims: Vec<i64> = match operation.target {
            ops::SOFTMAX | ops::SOFTMAX_ | ops::LOG_SOFTMAX_ | ops::CAT => {
                vec![operation.arg("dim")?]
            }
            ops::LAYER_NORM | ops::RMS_NORM => {
                let normalized: Vec<i64> = operation.arg("normalized_shape")?;
                (-(normalized.len() as i64)..0).collect()
            }
            ops::QUANTIZE | ops::DEQUANTIZE => operation
                .arg::<Option<Vec<i64>>>("axes")?
                .unwrap_or_default(),
            target if BLOCK_QUANTIZES.contains(&target) => operation.arg("axes")?,
            // Those they change.
            ops::SLICE | ops::PAD => {
                let shape = |value| module.shape(value).iter();
                let from = shape(operation.all_input_values()[0]);
                let sizes = from.zip(shape(operation.results[0])).enumerate();
                let changed = sizes.filter(|(_, (from, to))| from != to);
                return Ok(changed.map(|(dim, _)| dim).collect());
            }
            _ => vec![],
        };
        Ok(dims.into_iter().map(place).collect())
    }
}
