//! A pass of a plan as one `voyager.dispatch`: the model's ops on tiles.
use super::create::{ints, values};
use super::kernel::{sizes, At, Nest};
use super::{tile_and_grid, Dtypes, Lowering, Metadata, Run};
use crate::codegen::ir::module::{
    fail, Arg, Dtype, Module, OpId, Result, Source, Space, Type, ValueId,
};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views;
use crate::codegen::plan::{
    Held, Mapping, Operand, Pass, PassOp, Placed, Reduction, TileOp, Units,
};
use indexmap::{IndexMap, IndexSet};
use std::collections::HashMap;

/// The floats of PyTorch, the wider ones last.
const FLOATS: [&str; 4] = ["bfloat16", "float16", "float32", "float64"];

/// How a dispatch runs.
pub struct Dispatch<'a> {
    pub lowering: &'a dyn Lowering,
    pub mapping: Option<&'a Mapping>,
    /// The tiles its units use themselves, by the name they have for them.
    pub scratch: Vec<(&'static str, ValueId)>,
    /// What reports say of it.
    pub run: Run,
}

impl Dispatch<'_> {
    /// Writes it. `body` is given the tensor of each buffer it `reads`, and
    /// gives what goes into `outs`.
    pub fn write(
        self,
        m: &mut Module,
        metadata: &mut Metadata,
        reads: Vec<ValueId>,
        outs: &[ValueId],
        body: impl FnOnce(&mut Module, &mut Metadata, &HashMap<ValueId, Arg>) -> Result<Vec<Arg>>,
    ) -> Result<()> {
        let mapping = self.mapping.map(|mapping| self.lowering.mapping(mapping));
        let made = dispatch(m, metadata, reads, outs, mapping, &self.scratch, body)?;
        metadata.runs.insert(m[made].name.clone(), self.run);
        Ok(())
    }
}

/// Writes a `voyager.dispatch`. `scratch`: the tiles that its units use themselves, by the
/// name they have for them. `body` is given the tensor of each buffer it `reads`, and gives
/// what goes into `outs`.
pub fn dispatch(
    m: &mut Module,
    metadata: &mut Metadata,
    reads: Vec<ValueId>,
    outs: &[ValueId],
    mapping: Option<Arg>,
    scratch: &[(&'static str, ValueId)],
    body: impl FnOnce(&mut Module, &mut Metadata, &HashMap<ValueId, Arg>) -> Result<Vec<Arg>>,
) -> Result<OpId> {
    let ins: IndexSet<_> = reads.into_iter().collect();
    let given = ins
        .iter()
        .map(|&v| (m[v].name.clone(), m[v].typ.as_tensor()));
    let given: Vec<_> = given.collect();
    let given = given.iter().map(|(name, typ)| (&**name, typ.clone()));
    let region = m.fill(given.collect(), |m, tensors| {
        let mut found = HashMap::new();
        for (&buffer, &tensor) in ins.iter().zip(tensors) {
            let keeps = held(m, &metadata.dtypes, buffer);
            note(m, &mut metadata.dtypes, tensor, &keeps);
            found.insert(buffer, Arg::Value(tensor));
        }
        let given = body(m, metadata, &found)?;
        m.end(ops::YIELD, given)
    })?;
    let mut kwargs = IndexMap::new();
    kwargs.extend(mapping.map(|mapping| ("mapping".into(), mapping)));
    if !scratch.is_empty() {
        let scratch = scratch.iter();
        let scratch =
            scratch.map(|&(name, v)| Arg::List(vec![Arg::Str(name.into()), Arg::Value(v)]));
        kwargs.insert("scratch".into(), Arg::List(scratch.collect()));
    }
    let args = vec![values(&ins), values(outs)];
    let regions = vec![region];
    m.create_node(ops::DISPATCH, args, kwargs, regions, vec![], "dispatch")
}

/// What an op of a pass is on its tile: the op, its arguments, and the types
/// and names of its results.
pub struct TileCall {
    pub target: Target,
    pub args: Vec<Arg>,
    pub kwargs: IndexMap<String, Arg>,
    pub name: String,
}

impl Nest<'_> {
    /// What a pass reads at the indices of a step, and where it writes.
    pub fn tiles_of(
        &self,
        m: &mut Module,
        pass: &Pass,
        at: &At,
    ) -> Result<(Vec<Arg>, Vec<ValueId>)> {
        let mut read = vec![];
        for given in &pass.reads {
            read.push(Arg::Value(match &given.held {
                Held::Input(input) => self.input(*input)?,
                Held::Tile(buffer, part) => {
                    self.region(m, *buffer, part.as_ref(), given.padded.as_ref(), at)?
                }
            }));
        }
        let mut outs = vec![];
        for write in &pass.writes {
            let (part, padded) = (write.part.as_ref(), write.padded.as_ref());
            outs.push(self.region(m, write.into, part, padded, at)?);
        }
        Ok((read, outs))
    }

    /// Takes dims from a number that has more of them than what an op makes with it, else the op
    /// would give as many.
    fn take_dims(&self, m: &mut Module, pass: &Pass, read: &mut [Arg]) -> Result<()> {
        for (nth, given) in pass.reads.iter().enumerate() {
            let (Held::Input(_), &Arg::Value(number)) = (&given.held, &read[nth]) else {
                continue;
            };
            let reads = |op: &&PassOp| op.operands.contains(&Operand::Read(nth as u8));
            let dims = pass.ops.iter().filter(reads).map(|op| op.sizes.len());
            let shape = m.shape(number);
            let is_one = shape.iter().all(|&size| size == 1);
            if let Some(dims) = dims.min().filter(|&dims| is_one && dims < shape.len()) {
                read[nth] = Arg::Value(m.reshaped(number, &vec![1; dims])?);
            }
        }
        Ok(())
    }

    /// Writes a pass at the indices of a step.
    pub fn dispatch(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        pass: &Pass,
        at: &At,
    ) -> Result<()> {
        let (mut read, outs) = self.tiles_of(m, pass, at)?;
        self.take_dims(m, pass, &mut read)?;
        // By op, the number that it has the CPU read.
        let mut ahead = vec![None; pass.ops.len()];
        for (nth, op) in pass.ops.iter().enumerate() {
            let Some(&Operand::Read(from)) = op.operands.first() else {
                continue;
            };
            if op.what == TileOp::Scalar {
                let Arg::Value(buffer) = read[usize::from(from)] else {
                    return fail("a pass reads a number from no buffer");
                };
                ahead[nth] = Some(m.read_number(buffer)?);
            }
        }
        if pass.units == Units::default() {
            return self.run_on_cpu(m, metadata, pass, &read, ahead, &outs);
        }

        let found = |operand: &Operand| match *operand {
            Operand::None => Some(Arg::None),
            Operand::Read(from) => Some(read[usize::from(from)].clone()),
            Operand::Made { op, .. } => ahead[usize::from(op)].clone(),
        };
        let inside = pass
            .ops
            .iter()
            .zip(&ahead)
            .filter(|(_, ahead)| ahead.is_none());
        let inside = inside.flat_map(|(op, _)| op.operands.iter().filter_map(&found));
        let inside: Vec<_> = inside
            .filter_map(|operand| buffer_of(m, &operand))
            .collect();
        let mut scratch = vec![];
        for (table, buffer) in pass.regions() {
            scratch.push((table.name(), self.tile(m, buffer, at)?));
        }
        let plan = self.plan();
        let mapping = plan.mapping.as_ref();
        let slots = plan.buffers.iter().map(|buffer| buffer.slots);
        let (tile, grid) = tile_and_grid(plan, &self.planned.axes);
        let run = Dispatch {
            lowering: self.lowering,
            mapping: mapping.filter(|_| pass.units.matrix_op.is_some()),
            scratch,
            run: Run {
                price: pass.price,
                slots: slots.max().unwrap_or(1),
                tile,
                grid,
            },
        };
        run.write(m, metadata, inside, &outs, |m, metadata, tensors| {
            let inside = |arg: Arg| match &arg {
                Arg::Value(v) => tensors.get(v).cloned().unwrap_or(arg),
                _ => arg,
            };
            let mut made: Vec<Vec<Arg>> = vec![];
            for (nth, op) in pass.ops.iter().enumerate() {
                if let Some(given) = &ahead[nth] {
                    made.push(vec![inside(given.clone())]);
                    continue;
                }
                let operands = op.operands.iter().map(|operand| match *operand {
                    Operand::Made { op, result } => {
                        made[usize::from(op)][usize::from(result)].clone()
                    }
                    ref operand => inside(found(operand).unwrap_or(Arg::None)),
                });
                let operands: Vec<_> = operands.collect();
                if matches!(op.what, TileOp::Dense(_)) || self.is_named_anew(pass, op) {
                    // The order of dims is in the type here.
                    made.push(operands);
                    continue;
                }
                let typed = |m: &Module, dtypes: &Dtypes, made, target, operands: &[Arg]| {
                    match pass.writes.iter().position(|write| write.what == made) {
                        // The plan tells how a buffer is stored.
                        Some(at) => (dtype(&m[outs[at]].typ), held(m, dtypes, outs[at])),
                        None => self.dtype_of(m, dtypes, pass, made, target, operands),
                    }
                };
                let results = self.compute(m, metadata, pass, nth, operands, typed)?;
                made.push(results.into_iter().map(Arg::Value).collect());
            }
            let mut given = vec![];
            for (write, &out) in pass.writes.iter().zip(&outs) {
                let Operand::Made { op, result } = write.what else {
                    return fail("a pass writes what it does not compute");
                };
                let value = made[usize::from(op)][usize::from(result)].clone();
                given.push(self.as_written(m, metadata, value, out)?);
            }
            Ok(given)
        })
    }

    /// Has the CPU run the ops of a pass, each on whole buffers. It keeps the
    /// elements that the pass does not write. `ahead` has what is a view or a
    /// number.
    fn run_on_cpu(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        pass: &Pass,
        read: &[Arg],
        ahead: Vec<Option<Arg>>,
        outs: &[ValueId],
    ) -> Result<()> {
        let mut read = read.to_vec();
        for (own, given) in read.iter_mut().zip(&pass.reads) {
            // An input of one element lies in the shape that it has outside the kernel.
            if let (Held::Input(_), Some(value), &mut Arg::Value(buffer)) =
                (&given.held, given.value, &mut *own)
            {
                *own = Arg::Value(m.reshaped(buffer, self.from.shape(value))?);
            }
        }
        let mut made: Vec<Arg> = vec![];
        for (nth, ahead) in ahead.into_iter().enumerate() {
            if let Some(given) = ahead {
                made.push(given);
                continue;
            }
            let op = &pass.ops[nth];
            let operands = op.operands.iter().map(|operand| match *operand {
                Operand::None => Arg::None,
                Operand::Read(from) => read[usize::from(from)].clone(),
                Operand::Made { op, .. } => made[usize::from(op)].clone(),
            });
            let operands: Vec<_> = operands.collect();
            let call = self.call(op, operands.clone())?;
            if views::is_view(call.target) {
                let view = m.create_view(call.target, call.args, &call.name)?;
                made.push(Arg::Value(view));
                continue;
            }
            let what = Operand::Made {
                op: nth as u8,
                result: 0,
            };
            let out = match pass.writes.iter().position(|write| write.what == what) {
                Some(place) => outs[place],
                None => {
                    let dtypes = &metadata.dtypes;
                    let (dtype, keeps) =
                        self.dtype_of(m, dtypes, pass, what, call.target, &operands);
                    let kept = m.alloc(&op.sizes, &dtype, Space::Immediate, 1, &call.name)?;
                    note(m, &mut metadata.dtypes, kept, &keeps);
                    kept
                }
            };
            m.compute_into(call.target, call.args, call.kwargs, &[out], &call.name)?;
            made.push(Arg::Value(out));
        }
        Ok(())
    }

    /// Makes an op of a pass on its tensors. `typed` gives the dtype of each result, and
    /// PyTorch's.
    pub fn compute(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        pass: &Pass,
        nth: usize,
        operands: Vec<Arg>,
        typed: impl Fn(&Module, &Dtypes, Operand, Target, &[Arg]) -> (Dtype, String),
    ) -> Result<Vec<ValueId>> {
        let op = &pass.ops[nth];
        let count = self
            .region_op(op)
            .map_or(1, |own| self.from[own].results.len());
        let mut call = self.call(op, operands.clone())?;
        let is_number = |arg: &Arg| match arg {
            Arg::Value(value) => m[*value].typ.shape().iter().product::<i64>() == 1,
            _ => false,
        };
        let can_swap = [ops::ADD, ops::MUL].contains(&call.target) && call.kwargs.is_empty();
        if can_swap && self.lowering.streams_first() {
            if let [first, second] = &mut call.args[..] {
                if is_number(first) && !is_number(second) {
                    std::mem::swap(first, second);
                }
            }
        }
        let (mut types, mut kept_as) = (vec![], vec![]);
        for result in 0..count {
            let made = Operand::Made {
                op: nth as u8,
                result: result as u8,
            };
            let written = pass.writes.iter().position(|write| write.what == made);
            let shape = match written {
                Some(at) if count > 1 => match &pass.writes[at].part {
                    Some(part) => part.count.to_vec(),
                    None => sizes(&self.plan().buffers[pass.writes[at].into].tile),
                },
                _ if count > 1 => self.share_of(op, result)?,
                _ => op.sizes.to_vec(),
            };
            let (dtype, keeps) = typed(m, &metadata.dtypes, made, call.target, &operands);
            types.push(Type::Tensor { shape, dtype });
            kept_as.push(keeps);
        }
        let made = m.create_node(
            call.target,
            call.args,
            call.kwargs,
            vec![],
            types,
            &call.name,
        )?;
        let results = m[made].results.clone();
        for (&result, keeps) in results.iter().zip(kept_as) {
            note(m, &mut metadata.dtypes, result, &keeps);
        }
        Ok(results)
    }

    /// The dtype of a result that stays in the pass, and PyTorch's: those of
    /// the model's op, but where the pass has left out a cast ahead of it.
    pub fn dtype_of(
        &self,
        m: &Module,
        dtypes: &Dtypes,
        pass: &Pass,
        made: Operand,
        target: Target,
        operands: &[Arg],
    ) -> (Dtype, String) {
        let is_view = views::is_view(target);
        let own = self.value_of(pass, made).filter(|_| !is_view);
        let Some(own) = own else {
            // One that only the plan has gives the widest dtype it reads.
            let read = operands.iter().rev().filter_map(|arg| match arg {
                Arg::Value(v) => Some(*v),
                _ => None,
            });
            let widest = read.max_by_key(|&v| width(&held(m, dtypes, v)));
            let of = |v: ValueId| (dtype(&m[v].typ), held(m, dtypes, v));
            return widest.map_or((Dtype(String::new()), String::new()), of);
        };
        let (stored, keeps) = (dtype(&self.from[own].typ), held(self.from, self.held, own));
        // PyTorch's norms give the dtype of their input, whatever their weights have.
        let is_norm = [ops::RMS_NORM, ops::LAYER_NORM, ops::GROUP_NORM].contains(&target);
        let count = if is_norm { 1 } else { operands.len() };
        let arrays = operands[..count].iter().filter_map(|arg| match arg {
            Arg::Value(v) if !m[*v].typ.shape().is_empty() => Some(held(m, dtypes, *v)),
            _ => None,
        });
        let widest = arrays
            .filter(|name| width(name).is_some())
            .max_by_key(|name| width(name));
        let has_dtype = match self.from[own].source {
            Source::Result(op) => {
                let dtype = self.from[op].arg::<Option<&Dtype>>("dtype");
                matches!(dtype, Ok(Some(_)))
            }
            Source::Argument(_) => false,
        };
        let told = target == ops::CAST || target.is_matrix() || has_dtype;
        match widest.filter(|_| !told && width(&keeps).is_some()) {
            Some(widest) if stored.0 == keeps => (Dtype(widest.clone()), widest),
            Some(widest) => (stored, widest),
            None => (stored, keeps),
        }
    }

    /// The sizes of one of several results on a tile: it has the share of the
    /// tile that the whole result has of what the op reads, such as a scale per
    /// block.
    fn share_of(&self, op: &PassOp, result: usize) -> Result<Vec<i64>> {
        let Some(own) = self.region_op(op).map(|own| &self.from[own]) else {
            return fail("an op with several results that is none of the kernel");
        };
        let source = self.from[own.all_input_values()[0]].typ.shape();
        let whole = self.from[own.results[result]].typ.shape();
        if source.len() != op.sizes.len() || whole.len() != op.sizes.len() {
            return fail("a result of another rank than what the op reads is not built");
        }
        let dims = op.sizes.iter().zip(source.iter().zip(whole));
        Ok(dims
            .map(|(&n, (&from, &to))| (n * to + from - 1) / from)
            .collect())
    }

    /// `value` as the buffer `out` holds it.
    pub fn as_written(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        value: Arg,
        out: ValueId,
    ) -> Result<Arg> {
        let Arg::Value(made) = value else {
            return fail("a pass writes a number");
        };
        let typ = m[out].typ.as_tensor();
        if m[made].typ.shape() == typ.shape() {
            return Ok(value);
        }
        let shape = ints(typ.shape());
        let keeps = held(m, &metadata.dtypes, made);
        let name = m[made].name.clone();
        let args = vec![value, shape];
        let seen = m.create_node(
            ops::RESHAPE,
            args,
            IndexMap::new(),
            vec![],
            vec![typ],
            &name,
        )?;
        let seen = m[seen].results[0];
        note(m, &mut metadata.dtypes, seen, &keeps);
        Ok(Arg::Value(seen))
    }
}

/// What an op of the plan is.
impl Nest<'_> {
    /// The operation of the region that it computes, or computes a part of.
    fn region_op(&self, op: &PassOp) -> Option<OpId> {
        op.what.op()
    }

    /// The value of the region that an operand of a pass is, or is a part of.
    pub fn value_of(&self, pass: &Pass, operand: Operand) -> Option<ValueId> {
        match operand {
            Operand::None => None,
            Operand::Read(read) => pass.reads[usize::from(read)].value,
            Operand::Made { op, result } => {
                let op = &pass.ops[usize::from(op)];
                let own = || Some(self.from[op.what.op()?].results[usize::from(result)]);
                op.makes.or_else(own)
            }
        }
    }

    /// Whether an op is a clone beside others: a tile is dense already.
    pub fn is_named_anew(&self, pass: &Pass, op: &PassOp) -> bool {
        let target = |op: &PassOp| self.region_op(op).map(|own| self.from[own].target);
        let clones =
            |op: &PassOp| matches!(op.what, TileOp::Op(_)) && target(op) == Some(ops::CLONE);
        let computes = |op: &PassOp| !clones(op) && !target(op).is_some_and(views::is_view);
        clones(op) && pass.ops.iter().any(computes)
    }

    /// The op of PyTorch that computes it, on these operands.
    pub fn call(&self, op: &PassOp, operands: Vec<Arg>) -> Result<TileCall> {
        let sizes = |sizes: &[i64]| ints(sizes);
        let mut operands = operands.into_iter();
        let Some(own) = self.region_op(op).map(|own| &self.from[own]) else {
            let mut next = || operands.next().unwrap_or(Arg::None);
            let (target, args) = match &op.what {
                TileOp::View(shape) => (ops::RESHAPE, vec![next(), sizes(shape)]),
                TileOp::Permute(order) => {
                    let order: Vec<_> = order.iter().map(|&dim| dim as i64).collect();
                    (ops::PERMUTE, vec![next(), ints(&order)])
                }
                TileOp::Reduce { how, dims, keep } => {
                    // The reducer folds the last dims, counted from the end.
                    let back = match op.placed {
                        Placed::Reducer if *keep => op.sizes.len(),
                        Placed::Reducer => op.sizes.len() + dims.len(),
                        _ => 0,
                    };
                    let dims = dims.iter().map(|&dim| dim as i64 - back as i64);
                    let dims = ints(&dims.collect::<Vec<_>>());
                    let target = match how {
                        Reduction::Max => ops::AMAX,
                        _ => ops::SUM,
                    };
                    (target, vec![next(), dims, Arg::Bool(*keep)])
                }
                TileOp::Add => (ops::ADD, vec![next(), next()]),
                TileOp::Multiply => (ops::MUL, vec![next(), next()]),
                TileOp::Scale(by) => (ops::MUL_SCALAR, vec![next(), Arg::Float(*by)]),
                TileOp::Reciprocal => (ops::RECIPROCAL, vec![next()]),
                TileOp::Scalar => (ops::LOCAL_SCALAR_DENSE, vec![next()]),
                TileOp::Clone => (ops::CLONE, vec![next()]),
                other => return fail(format!("{other:?} is no op of a tile")),
            };
            let name = target.to_string();
            let name = name.split('.').nth(1).unwrap_or(&name).to_string();
            return Ok(TileCall {
                target,
                args,
                kwargs: IndexMap::new(),
                name,
            });
        };
        let mut call = TileCall {
            target: own.target,
            args: own.args.clone(),
            kwargs: own.kwargs.clone(),
            name: own.name.clone(),
        };
        for arg in call.args.iter_mut().chain(call.kwargs.values_mut()) {
            replace_values(arg, &mut operands);
        }
        if call.target == ops::VIEW {
            // A tile with a repeated dim has no other view of its memory.
            call.target = ops::RESHAPE;
        }
        match &op.what {
            TileOp::Resize(_, shape) => {
                if own.target != ops::EXPAND {
                    // It only names the elements of the tile anew.
                    call.target = ops::RESHAPE;
                }
                call.args.truncate(1);
                call.args.push(sizes(shape));
            }
            TileOp::Unpadded(_) => {
                let sides: Vec<i64> = own.arg("padding")?;
                call.set("padding", ints(&vec![0; sides.len()]));
            }
            TileOp::Pack(_) => {
                let count = operands.next().unwrap_or(Arg::None);
                call.set("indptr_offset", count);
            }
            _ => {}
        }
        let groups = match own.target {
            ops::GROUP_NORM => "num_groups",
            ops::CONV1D | ops::CONV2D => "groups",
            _ => return Ok(call),
        };
        let count: i64 = own.arg(groups)?;
        if count > 1 {
            // A tile has whole groups of the channels.
            let channels = self.from.shape(own.results[0])[1];
            call.set(groups, Arg::Int(count * op.sizes[1] / channels));
        }
        Ok(call)
    }
}

impl TileCall {
    fn set(&mut self, name: &str, arg: Arg) {
        let place = self.target.schema().position(name);
        match place.and_then(|place| self.args.get_mut(place)) {
            Some(given) => *given = arg,
            None => drop(self.kwargs.insert(name.into(), arg)),
        }
    }
}

/// Puts the next of `operands` in place of every value in `arg`.
fn replace_values(arg: &mut Arg, operands: &mut impl Iterator<Item = Arg>) {
    match arg {
        Arg::Value(_) => *arg = operands.next().unwrap_or(Arg::None),
        Arg::List(items) => items
            .iter_mut()
            .for_each(|item| replace_values(item, operands)),
        _ => {}
    }
}

pub fn dtype(typ: &Type) -> Dtype {
    match typ {
        Type::Tensor { dtype, .. } | Type::Memref { dtype, .. } => dtype.clone(),
        Type::Index => Dtype("int64".into()),
        Type::Bool => Dtype("bool".into()),
    }
}

/// How wide a float of PyTorch is, among the others; None for another dtype.
pub fn width(dtype: &str) -> Option<usize> {
    FLOATS.iter().position(|&float| float == dtype)
}

fn buffer_of(m: &Module, arg: &Arg) -> Option<ValueId> {
    match arg {
        Arg::Value(v) if matches!(m[*v].typ, Type::Memref { .. }) => Some(*v),
        _ => None,
    }
}

/// The dtype PyTorch holds a value in.
pub fn held(m: &Module, dtypes: &Dtypes, value: ValueId) -> String {
    let value = m.viewed(value);
    let told = dtypes.get(&m[value].name).cloned();
    told.unwrap_or_else(|| dtype(&m[value].typ).0)
}

/// Notes it, where it is not the one the chip stores.
pub fn note(m: &Module, dtypes: &mut Dtypes, value: ValueId, held: &str) {
    if dtype(&m[value].typ).0 != held {
        dtypes.insert(m[value].name.clone(), held.into());
    }
}
