//! Trainium's part of bufferization: how a tile lies on the partitions, and what a pass is.
//!
//! A dispatch computes in float32 what TensorE gives and all that rides it; a cast stands
//! where the tile is written. The views ahead of its first op stand ahead of the dispatch,
//! so that the type of each operand tells where its elements lie.
use super::cost;
use super::dialect::{targets, COLUMNS, COPIES, ENGINE, PARTITIONS, PSUM};
use super::hardware::Hardware;
use super::instructions::{self, Pair, Work};
use super::planner::{free_banks, own_tiles, padded_row};
use crate::codegen::bufferize::dispatch::{dispatch, dtype, held, note, width};
use crate::codegen::bufferize::{
    self, sizes, Allocation, At, Dtypes, Kernel, Kernels, Lowering, Metadata, Nest, Pieces,
};
use crate::codegen::ir::module::{
    fail, Arg, Dtype, Error, Module, OpId, Result, Space, Type, ValueId,
};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views;
use crate::codegen::memory::Widths;
use crate::codegen::plan::{
    Buffer, DmaCopy, Few, Layout, Mapping, Operand, Pass, PassId, PassOp, Placed, Plan, TileOp,
    Window,
};
use crate::codegen::planning::moves::strides;
use crate::codegen::planning::{self, refusal::Refusal};
use indexmap::IndexMap;
use std::collections::HashMap;

mod attention;
mod blocks;
mod gather;
mod staging;

/// Two ops of a pass as one, which reads the tile of the first and what stands beside each.
fn one_instruction(
    nest: &Nest<'_>,
    m: &mut Module,
    ops: [&PassOp; 2],
    pair: &Pair,
    find: impl Fn(&Operand) -> Arg,
) -> Result<Arg> {
    let mut args = vec![find(&ops[0].operands[pair.data[0]])];
    let mut kwargs = IndexMap::new();
    let mut name = String::new();
    for (nth, op) in ops.into_iter().enumerate() {
        let Some(own) = op.what.op().map(|id| &nest.from[id]) else {
            return fail("a pair of what is no op");
        };
        let number = |name: &str| match own.arg::<&Arg>(name)? {
            Arg::Int(n) => Ok(*n as f64),
            Arg::Float(x) => Ok(*x),
            _ => fail("a number that is computed"),
        };
        let (sign, by) = match own.target {
            ops::ADD => ("add", None),
            ops::ADD_SCALAR => ("add", Some(number("other")?)),
            ops::SUB => ("subtract", None),
            ops::SUB_SCALAR | ops::RSUB_SCALAR => ("subtract", Some(number("other")?)),
            ops::MUL | ops::DEQUANTIZE => ("multiply", None),
            ops::MUL_SCALAR => ("multiply", Some(number("other")?)),
            other => return fail(format!("{other} as one of a pair")),
        };
        args.push(match by {
            Some(_) => Arg::None,
            None => find(&op.operands[1 - pair.data[nth]]),
        });
        let is_reversed =
            own.target == ops::RSUB_SCALAR || own.target == ops::SUB && pair.data[nth] == 1;
        kwargs.insert(format!("op{nth}"), Arg::Str(sign.into()));
        if let Some(by) = by {
            kwargs.insert(format!("number{nth}"), Arg::Float(by));
        }
        if is_reversed {
            kwargs.insert(format!("reverse{nth}"), Arg::Bool(true));
        }
        name.clone_from(&own.name);
    }
    // The instruction computes in float32, whatever it reads, and gives what the graph says.
    let Some(second) = ops[1].what.op().map(|id| nest.from[id].results[0]) else {
        return fail("a pair of what is no op");
    };
    let dtype = dtype(&nest.from[second].typ);
    kwargs.insert("dtype".into(), Arg::Dtype(dtype.clone()));
    let typ = Type::Tensor {
        shape: ops[1].sizes.to_vec(),
        dtype,
    };
    let target = targets().tensor_scalar;
    let made = m.create_node(target, args, kwargs, vec![], vec![typ], &name)?;
    let made = m[made].results[0];
    Ok(Arg::Value(made))
}

/// The module with its loop nests, and the dtypes PyTorch holds its values in.
pub fn bufferize(
    module: &Module,
    dtypes: &Dtypes,
    widths: &Widths,
    kernels: &Kernels,
    pieces: &Pieces,
    hardware: &Hardware,
) -> Result<(Module, Metadata)> {
    let mut core = Core::default();
    let mut kernels = kernels.clone();
    let failed = |refusal: Refusal| Error::new(refusal.reason);
    for (&kernel, planned) in &mut kernels {
        match planned {
            Kernel::Nest(planned) => {
                let own = works_of(module, dtypes, widths, kernel, &planned.plan, hardware);
                let (plan, own) = own.map_err(failed)?;
                planned.plan = plan;
                core.works.insert(kernel, own);
            }
            Kernel::Scheduled {
                op,
                block: Some(block),
                ..
            } => {
                let nest = blocks::Nest::of(module, widths, *op, block, hardware);
                core.blocks.insert(kernel, nest.map_err(failed)?);
            }
            Kernel::Scheduled { op, tile, .. } if module[*op].target == ops::ATTENTION_BACKWARD => {
                let nest = attention::backward::Nest::of(module, widths, *op, tile, hardware);
                core.backwards.insert(kernel, nest.map_err(failed)?);
            }
            Kernel::Scheduled { op, tile, .. } => {
                let nest = attention::Nest::of(module, widths, *op, tile, hardware);
                core.attentions.insert(kernel, nest.map_err(failed)?);
            }
            Kernel::Attention(_) => return fail("an attention of another backend"),
        }
    }
    bufferize::bufferize(module, dtypes, &kernels, pieces, &core)
}

/// The plan as the program has it, and what each of its passes comes to.
fn works_of(
    module: &Module,
    dtypes: &Dtypes,
    widths: &Widths,
    kernel: OpId,
    plan: &Plan,
    hardware: &Hardware,
) -> std::result::Result<(Plan, Vec<Work>), Refusal> {
    let plan = staging::staged(plan)?;
    let kernel = planning::kernel::Kernel::read(module, kernel, dtypes, widths, hardware)?;
    let passes = plan.passes.iter();
    let works = passes.map(|pass| instructions::of(&kernel, &plan, pass, hardware));
    let mut works: Vec<Work> = works.collect::<std::result::Result<_, _>>()?;
    let free = free_banks(&works, hardware)?;
    for (pass, work) in plan.passes.iter().zip(&mut works) {
        if let Some(swap) = work.swap {
            let dtype = plan.buffers[pass.writes[0].into].stored_as;
            let slots = free.min(instructions::TURNS);
            work.own
                .push(swap.own(hardware.psum_bank_bytes, slots, dtype));
        }
    }
    Ok((plan, works))
}

#[derive(Default)]
struct Core<'a> {
    /// By kernel and pass.
    works: HashMap<OpId, Vec<Work>>,
    attentions: HashMap<OpId, attention::Nest<'a>>,
    /// The backwards of attentions.
    backwards: HashMap<OpId, attention::backward::Nest<'a>>,
    blocks: HashMap<OpId, blocks::Nest<'a>>,
    /// In the block of a `block_gemm`: how its rows come and go.
    rows: Option<blocks::Rows>,
}

impl Core<'_> {
    /// The tiles that a pass has for itself: those of `Nest::own`, one behind the other
    /// where several are alike.
    fn scratch(&self, nest: &Nest<'_>, pass: PassId) -> Vec<(&'static str, ValueId)> {
        let works = &self.works[&nest.kernel];
        let all = own_tiles(works);
        let mut taken = vec![false; all.len()];
        let own = works[pass].own.iter().filter_map(|own| {
            let mut free = (0..all.len()).filter(|&at| !taken[at] && all[at].is_like(own));
            let at = free.next()?;
            taken[at] = true;
            Some((own.name, nest.own[at]))
        });
        own.collect()
    }
}

impl Lowering for Core<'_> {
    fn reaches(&self, buffer: &Buffer, copy: &DmaCopy, there: &Type) -> bool {
        if views::is_dense(there) {
            return true;
        }
        let steps = views::layout_of(there).strides;
        // One that sees the tensor in another shape needs it in one run.
        if copy.moves.seen_as.is_some() || copy.strides.len() != steps.len() {
            return false;
        }
        let place = |dim: usize| copy.moves.order.map_or(dim, |order| order[dim]);
        let own: Vec<i64> = strides(there.shape()).collect();
        let mut dims = copy
            .landed(buffer)
            .iter()
            .zip(copy.strides.iter())
            .enumerate();
        if !dims.all(|(dim, (own_dim, &step))| own_dim.size == 1 || step == own[place(dim)]) {
            // It lies there in other dims than the copy counts by.
            return cost::copies::is_copied_as(buffer, copy, there.shape(), &steps);
        }
        let steps = Few::collect((0..steps.len()).map(|dim| steps[place(dim)]));
        let moved = steps.map(|strides| DmaCopy { strides, ..*copy });
        moved.is_ok_and(|copy| cost::copies::is_copied(buffer, buffer.layout, &copy, PARTITIONS))
    }
    fn allocation(&self, buffer: &Buffer) -> Allocation {
        let all = sizes(&buffer.tile);
        let mut attributes = vec![];
        let shape = match buffer.layout {
            Some(Layout::Rows { along, copies }) => {
                if copies > 1 {
                    attributes.push((COPIES, Arg::Int(copies)));
                }
                let (rows, row) = all.split_at(all.len() - along);
                let (rows, row) = (rows.iter().product(), row.iter().product());
                let padded = padded_row(buffer.stored_as, row);
                if padded != row {
                    attributes.push((COLUMNS, Arg::Int(padded)));
                }
                vec![rows, row]
            }
            Some(Layout::Cut { parts }) => vec![parts, buffer.elements() / parts],
            Some(Layout::Sums { along, columns }) => {
                attributes.push((COLUMNS, Arg::Int(columns)));
                let (rows, row) = all.split_at(all.len() - along);
                vec![rows.iter().product(), row.iter().product()]
            }
            None => all,
        };
        let space = match buffer.layout {
            Some(Layout::Sums { .. }) => PSUM,
            _ => Space::Scratchpad,
        };
        Allocation {
            shape,
            space,
            attributes,
        }
    }

    fn own_tiles(
        &self,
        nest: &Nest<'_>,
        m: &mut Module,
        metadata: &mut Metadata,
    ) -> Result<Vec<ValueId>> {
        for (buffer, &tile) in nest.plan().buffers.iter().zip(&nest.tiles) {
            if let Some(border) = buffer.border {
                let args = vec![Arg::Value(tile), Arg::Float(border)];
                m.create_node(ops::FILL, args, IndexMap::new(), vec![], vec![], "border")?;
            }
        }
        let mut tiles = vec![];
        for own in own_tiles(&self.works[&nest.kernel]) {
            let (shape, dtype) = ([PARTITIONS, own.columns], Dtype(own.dtype.name().into()));
            let tile = m.alloc(&shape, &dtype, own.space, own.slots, own.name)?;
            // A swap's is held as the tile that it writes.
            let mut buffers = nest.plan().buffers.iter();
            if let Some(like) = buffers.position(|buffer| buffer.stored_as == own.dtype) {
                let keeps = held(m, &metadata.dtypes, nest.tiles[like]);
                note(m, &mut metadata.dtypes, tile, &keeps);
            }
            tiles.push(tile);
        }
        Ok(tiles)
    }

    fn pass(
        &self,
        nest: &Nest<'_>,
        m: &mut Module,
        metadata: &mut Metadata,
        id: PassId,
        at: &At,
    ) -> Result<()> {
        if self.works[&nest.kernel][id].is_gather {
            return self.gather(nest, m, metadata, id, at);
        }
        let (pass, scratch) = (&nest.plan().passes[id], self.scratch(nest, id));
        let (read, outs) = nest.tiles_of(m, pass, at)?;
        let ahead = views_ahead(nest, m, pass, &read, at)?;
        let from_outside = |operand: &Operand| match *operand {
            Operand::None => Some(Arg::None),
            Operand::Read(from) => Some(read[usize::from(from)].clone()),
            Operand::Made { op, .. } => ahead[usize::from(op)].map(Arg::Value),
        };
        let computed = pass.ops.iter().zip(&ahead);
        let computed = computed.filter(|(_, ahead)| ahead.is_none());
        let operands = computed.flat_map(|(op, _)| op.operands.iter());
        // A tile that is only copied is written as it is read.
        let given = pass.writes.iter().map(|write| &write.what);
        let reads = operands.chain(given).filter_map(from_outside);
        let reads = reads.filter_map(|arg| match arg {
            Arg::Value(buffer) => Some(buffer),
            _ => None,
        });
        let reads = reads.collect();
        let made = dispatch(
            m,
            metadata,
            reads,
            &outs,
            None,
            &scratch,
            |m, metadata, tensors| {
                let mut made: Vec<Vec<Arg>> = vec![];
                let find = |operand: &Operand, made: &[Vec<Arg>]| match from_outside(operand) {
                    Some(Arg::Value(buffer)) => tensors[&buffer].clone(),
                    Some(other) => other,
                    None => match *operand {
                        Operand::Made { op, result } => {
                            made[usize::from(op)][usize::from(result)].clone()
                        }
                        _ => Arg::None,
                    },
                };
                for (nth, op) in pass.ops.iter().enumerate() {
                    let mut pairs = self.works[&nest.kernel][id].pairs.iter();
                    let is_waiting = |pair: &Pair| pair.first == nth || pair.casts.contains(&nth);
                    let pair = pairs.find(|pair| is_waiting(pair) || pair.second == nth);
                    if ahead[nth].is_some() || pair.is_some_and(is_waiting) {
                        made.push(vec![]);
                        continue;
                    }
                    if let Some(pair) = pair {
                        let both = [pair.first, pair.second].map(|nth| &pass.ops[nth]);
                        let find = |own: &Operand| find(own, &made);
                        let own = one_instruction(nest, m, both, pair, find)?;
                        made.push(vec![own]);
                        continue;
                    }
                    let operands: Vec<_> = op.operands.iter().map(|own| find(own, &made)).collect();
                    if nest.is_named_anew(pass, op) {
                        made.push(operands);
                        continue;
                    }
                    if let TileOp::Part(part) = &op.what {
                        made.push(vec![part_of(m, &operands[0], part)?]);
                        continue;
                    }
                    let typed =
                        |m: &Module, dtypes: &Dtypes, made, target: Target, operands: &[Arg]| {
                            match target.is_matrix() {
                                true => (Dtype("float32".into()), "float32".into()),
                                false => nest.dtype_of(m, dtypes, pass, made, target, operands),
                            }
                        };
                    let results = nest.compute(m, metadata, pass, nth, operands, typed)?;
                    made.push(results.into_iter().map(Arg::Value).collect());
                }
                let mut given = vec![];
                for (write, &out) in pass.writes.iter().zip(&outs) {
                    let value = rounded(m, &mut metadata.dtypes, find(&write.what, &made), out)?;
                    given.push(nest.as_written(m, metadata, value, out)?);
                }
                Ok(given)
            },
        )?;
        if self.works[&nest.kernel][id].leaves_by_scalar {
            m.update_arg(made, ENGINE, Arg::Str("scalar".into()))?;
        }
        Ok(())
    }

    fn load(
        &self,
        m: &mut Module,
        from: ValueId,
        into: ValueId,
        starts: Vec<Arg>,
        how: Vec<(&str, Arg)>,
    ) -> Result<()> {
        match self.rows.as_ref().filter(|rows| rows.input == from) {
            Some(rows) => rows.gather(m, into, starts, how),
            None => m.load(from, into, starts, how),
        }
    }

    fn store(
        &self,
        m: &mut Module,
        from: ValueId,
        into: ValueId,
        starts: Vec<Arg>,
        how: Vec<(&str, Arg)>,
    ) -> Result<()> {
        let rows = self.rows.as_ref();
        match rows.and_then(|rows| Some((rows, rows.whole(into)?))) {
            Some((rows, whole)) => rows.scatter(m, [from, whole], starts, how),
            None => m.store(from, into, starts, how),
        }
    }

    fn scheduled(
        &self,
        kernel: OpId,
        m: &mut Module,
        metadata: &mut Metadata,
        buffers: &HashMap<ValueId, ValueId>,
        outputs: &[ValueId],
    ) -> Result<()> {
        if let Some(blocks) = self.blocks.get(&kernel) {
            return blocks.write(m, metadata, buffers, outputs);
        }
        if let Some(backward) = self.backwards.get(&kernel) {
            return backward.write(m, metadata, buffers, outputs);
        }
        self.attentions[&kernel].write(m, metadata, buffers, outputs)
    }

    fn keeps_numbers(&self) -> bool {
        false
    }

    fn mapping(&self, _: &Mapping) -> Arg {
        Arg::None
    }
}

/// By op, the view that it is of a tile, if nothing is computed ahead of it.
fn views_ahead(
    nest: &Nest<'_>,
    m: &mut Module,
    pass: &Pass,
    read: &[Arg],
    at: &At,
) -> Result<Vec<Option<ValueId>>> {
    let mut ahead: Vec<Option<ValueId>> = vec![];
    for op in &pass.ops {
        let from = match op.operands.first() {
            Some(&Operand::Read(from)) => match read[usize::from(from)] {
                Arg::Value(tile) => Some(tile),
                _ => None,
            },
            Some(&Operand::Made { op, .. }) => ahead[usize::from(op)],
            _ => None,
        };
        ahead.push(match from.filter(|_| is_view(nest, op)) {
            Some(from) => Some(view(nest, m, op, from, at)?),
            None => None,
        });
    }
    Ok(ahead)
}

fn is_view(nest: &Nest<'_>, op: &PassOp) -> bool {
    match op.what {
        TileOp::Op(id) => views::is_view(nest.from[id].target),
        TileOp::View(_) | TileOp::Resize(..) | TileOp::Part(_) => true,
        // TensorE moves the elements.
        TileOp::Permute(_) => op.placed != Placed::Transpose,
        _ => false,
    }
}

fn view(nest: &Nest<'_>, m: &mut Module, op: &PassOp, from: ValueId, at: &At) -> Result<ValueId> {
    if let TileOp::Part(part) = &op.what {
        return nest.part(m, from, part, at);
    }
    let call = nest.call(op, vec![Arg::Value(from)])?;
    let target = match call.target {
        ops::RESHAPE => ops::VIEW,
        other => other,
    };
    m.create_view(target, call.args, &call.name)
}

/// So many elements of each dim of a tensor that a pass has computed.
fn part_of(m: &mut Module, value: &Arg, part: &Window) -> Result<Arg> {
    let Arg::Value(mut own) = *value else {
        return fail("a part of a number");
    };
    for (dim, &count) in part.count.iter().enumerate() {
        let mut typ = m[own].typ.clone();
        let Type::Tensor { shape, .. } = &mut typ else {
            return fail("a part of no tensor");
        };
        if shape[dim] == count {
            continue;
        }
        shape[dim] = count;
        let (start, step) = (part.start[dim].at, part.step[dim]);
        let place = [dim as i64, start, start + count * step, step].map(Arg::Int);
        let args = [vec![Arg::Value(own)], place.to_vec()].concat();
        own = create(m, ops::SLICE, args, IndexMap::new(), typ, "part")?;
    }
    Ok(Arg::Value(own))
}

/// `value` in the dtype of the buffer `out`, if both are floats.
fn rounded(m: &mut Module, dtypes: &mut Dtypes, value: Arg, out: ValueId) -> Result<Arg> {
    let Arg::Value(made) = value else {
        return Ok(value);
    };
    let (from, into) = (held(m, dtypes, made), held(m, dtypes, out));
    let stored = dtype(&m[out].typ);
    if from == into || width(&from).is_none() || width(&stored.0).is_none() {
        return Ok(value);
    }
    let typ = Type::Tensor {
        shape: m.shape(made).to_vec(),
        dtype: stored.clone(),
    };
    let how = IndexMap::from([("dtype".to_string(), Arg::Dtype(stored))]);
    let cast = create(m, ops::CAST, vec![value], how, typ, "rounded")?;
    note(m, dtypes, cast, &into);
    Ok(Arg::Value(cast))
}

fn create(
    m: &mut Module,
    target: Target,
    args: Vec<Arg>,
    kwargs: IndexMap<String, Arg>,
    typ: Type,
    name: &str,
) -> Result<ValueId> {
    let made = m.create_node(target, args, kwargs, vec![], vec![typ], name)?;
    Ok(m[made].results[0])
}
