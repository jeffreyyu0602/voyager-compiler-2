//! The one translation between the planner's program and the IR: it goes when the
//! planner reads the region itself.
//!
//! The planner plans a copy of a kernel that it has rewritten, in a program of
//! its own. This puts that copy into the kernel's region, and tells which
//! operation of the region each op of the plan is. No op of the IR has a
//! layout, so an op that has one becomes the plain op on `aten.permute` views,
//! in the region and in the plan.
use super::planner::attention::cost_of;
use super::planner::rewrites::Draft;
use super::program::{
    self, Args, Kernel, Op, OpId, OpKind, PlannedAttention, Program, Source, Value, ValueId,
};
use super::refusal::Refusal;
use crate::codegen::bufferize::attention::{self, Attention};
use crate::codegen::bufferize::{tile_and_grid, Dtypes, Planned, Run};
use crate::codegen::ir::layouts::{self, order, LAYOUT_TWINS, OPERANDS, TOLD_BY_TYPES};
use crate::codegen::ir::module::{self as ir, fail, Arg, Dtype, Error, Module, Result, Type};
use crate::codegen::ir::ops::{self, ArgType, Target};
use crate::codegen::plan::{Few, Held, Moves, Operand, PassOp, Placed, Plan, ProductUnit, TileOp};
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};

const ATTENTIONS: [&str; 2] = ["aten.scaled_dot_product_attention", "quantized_ops.sdpa_mx"];

/// Puts the kernel as `planned` has it into the region of `kernel`, which takes
/// `operands` in the order the planner's program does.
pub fn place(
    module: &mut Module,
    dtypes: &mut Dtypes,
    kernel: ir::OpId,
    planned: &program::Planned,
    operands: &[ir::ValueId],
) -> Result<Planned> {
    let (mut program, mut plan) = (planned.program.clone(), planned.plan.clone());
    complete(&mut program);
    let views = separate_layouts(&mut program)?;
    list_views(&mut plan, &program, &views)?;
    let given = module[kernel].results.iter().map(|&v| &module[v].typ);
    tell_stored_dtypes(&mut program, &mut plan, given);

    let region = module[kernel].regions[0];
    for op in module[region].operations.clone().into_iter().rev() {
        module.erase_node(op)?;
    }
    let mut operands = operands.iter().copied();
    let mut placed = Planned {
        inputs: vec![],
        axes: planned.axes.clone(),
        ops: HashMap::new(),
        values: HashMap::new(),
        plan,
    };
    let inputs = program.main().inputs.clone();
    for &input in &inputs {
        let stands = match program.values[input].source {
            // Another read of an input is no operand of its own.
            Source::SecondRead(first) => placed.values.get(&first).copied(),
            Source::Run { .. } => None,
            _ => operands.next(),
        };
        placed.inputs.push(stands);
        placed.values.extend(stands.map(|value| (input, value)));
    }
    let outer = module.inserting_at_end(region);
    let mut writer = Writer {
        module,
        dtypes,
        program: &program,
        placed,
    };
    for input in inputs {
        if let Source::Run { of, dim, start } = program.values[input].source {
            writer.write_run(input, of, dim, start)?;
        }
    }
    for &op in &program.main().order {
        writer.write(op)?;
    }
    let given = program.main().results.iter().map(|v| writer.arg(v));
    let args = vec![Arg::List(given.collect::<Result<_>>()?)];
    let Writer { module, placed, .. } = writer;
    module.create_node(ops::YIELD, args, IndexMap::new(), vec![], vec![], "end")?;
    module.inserting_at(outer);
    Ok(placed)
}

/// The plan of a flash attention, whose kernel the planner leaves as it is. Its
/// loads do the moves ahead of it.
pub fn attention(
    module: &Module,
    kernel: ir::OpId,
    body: &Kernel,
    planned: &PlannedAttention,
    operands: &[ir::ValueId],
) -> Result<Attention> {
    let region = module[module[kernel].regions[0]].operations.iter().copied();
    let mut found = region.filter(|&op| ATTENTIONS.contains(&&*module[op].target.to_string()));
    let Some(op) = found.next() else {
        return fail("a kernel without an attention");
    };
    let mut draft = Draft::new(body);
    let loads = draft.loads().map_err(|why: Refusal| Error(why.reason))?;
    let program = &draft.program;
    let mut given = operands.iter().copied();
    let mut stands: HashMap<ValueId, ir::ValueId> = HashMap::new();
    for &input in &program.main().inputs {
        let value = match program.values[input].source {
            Source::SecondRead(first) => stands.get(&first).copied(),
            _ => given.next(),
        };
        stands.extend(value.map(|value| (input, value)));
    }
    let mut ops = program.main().order.iter().map(|&op| &program[op]);
    let own = ops.find(|op| op.kind == OpKind::Attention);
    let mut read = HashMap::new();
    for (argument, value) in own.into_iter().flat_map(|op| op.args.values()) {
        let load = loads.iter().find(|load| load.value == value);
        let Some(&tensor) = stands.get(&load.map_or(value, |load| load.input)) else {
            return fail(format!(
                "an attention that computes its {argument} is not built"
            ));
        };
        let moves = load.map(|load| {
            let combined = &load.moves;
            let regroups = combined.copy.seen_as.is_some() || combined.pieces.is_some();
            match regroups || combined.repeat.iter().any(|&times| times != 1) {
                true => fail(format!(
                    "a load that repeats or regroups the {argument} of an attention is not built"
                )),
                false => Ok(Moves {
                    order: Some(combined.order),
                    ..combined.copy
                }),
            }
        });
        read.insert(argument.to_owned(), (tensor, moves.transpose()?));
    }
    let (request, plan) = (&planned.request, &planned.plan);
    let tiles = plan.buffers.iter().enumerate().map(|(nth, buffer)| {
        let group = buffer.bank_group;
        let before = plan.buffers[..nth].iter().filter(|b| b.bank_group == group);
        attention::Tile {
            part: buffer.part,
            slots: buffer.slots,
            bank: group.map(|group| (group as i64, before.count() as i64)),
        }
    });
    let mut products = vec![];
    for answer in &plan.products {
        let (Some((_, own)), Some(cost)) = (&answer.winner, cost_of(answer)) else {
            return fail("a product of an attention has no plan");
        };
        let units = own.passes[own.order[0]].units;
        let (tile, grid) = tile_and_grid(own, &answer.axes);
        products.push(attention::Product {
            run: Run {
                price: cost.price,
                slots: own.buffers.iter().map(|b| b.slots).max().unwrap_or(1),
                tile,
                grid,
            },
            units,
            mapping: own.mapping,
            by_rows: cost.by_rows,
            by_dots: units.product != Some(ProductUnit::Array),
        });
    }
    let named = |dtype: program::Dtype| Dtype(dtype.name().into());
    Ok(Attention {
        op,
        rows: plan.tile[0],
        keys: plan.tile[1],
        grid: plan.grid.clone(),
        head: plan.head,
        tiles: tiles.collect(),
        products,
        scores: named(request.scores),
        causal_mask: request.causal_mask.map(named),
        key_zero: request.key_zero,
        prices: plan.cost.prices.clone(),
        operands: read,
    })
}

struct Writer<'a> {
    module: &'a mut Module,
    dtypes: &'a mut Dtypes,
    program: &'a Program,
    placed: Planned,
}

impl Writer<'_> {
    fn write(&mut self, id: OpId) -> Result<()> {
        let op = &self.program[id];
        let mut target = Target::find(op.target.trim_end_matches(".default"))?;
        let args = op.args.by_place().iter().map(|(_, arg)| self.arg(arg));
        let args: Vec<_> = args.collect::<Result<_>>()?;
        let kwargs = op.args.by_name().iter();
        let kwargs = kwargs.map(|(name, arg)| Ok((name.clone(), self.arg(arg)?)));
        let kwargs = kwargs.collect::<Result<_>>()?;
        let is_number = |arg: &Arg| matches!(arg, Arg::Int(_) | Arg::Float(_));
        let mut pairs = target.schema().arguments.iter().zip(&args);
        if pairs.any(|(argument, arg)| argument.typ == ArgType::Tensor && is_number(arg)) {
            target = Target::find(&target.to_string().replace(".Tensor", ".Scalar"))?;
        }
        let made = self.create(target, args, kwargs, &op.results, &op.name)?;
        self.placed.ops.insert(id, made);
        Ok(())
    }

    fn create(
        &mut self,
        target: Target,
        args: Vec<Arg>,
        kwargs: IndexMap<String, Arg>,
        results: &[ValueId],
        name: &str,
    ) -> Result<ir::OpId> {
        let types = results.iter().map(|&v| typed(&self.program.values[v]));
        let types = types.collect();
        let made = self
            .module
            .create_node(target, args, kwargs, vec![], types, name)?;
        for (&result, &value) in results.iter().zip(&self.module[made].results) {
            let held = &self.program.values[result];
            if held.computed_as != held.stored_as {
                let name = self.module[value].name.clone();
                self.dtypes.insert(name, held.computed_as.name().into());
            }
            self.placed.values.insert(result, value);
        }
        Ok(made)
    }

    fn arg(&self, arg: &program::Arg) -> Result<Arg> {
        Ok(match arg {
            program::Arg::Value(v) => match self.placed.values.get(v) {
                Some(&value) => Arg::Value(value),
                None => {
                    let name = &self.program.values[*v].name;
                    return fail(format!("nothing in the planned kernel makes {name}"));
                }
            },
            program::Arg::None => Arg::None,
            program::Arg::Bool(b) => Arg::Bool(*b),
            program::Arg::Int(n) => Arg::Int(*n),
            program::Arg::Float(x) => Arg::Float(*x),
            program::Arg::Text(text) => Arg::Str(text.clone()),
            program::Arg::Dtype(dtype) => Arg::Dtype(Dtype(dtype.name().into())),
            program::Arg::Torch { name, .. } => Arg::Str(name.clone()),
            program::Arg::Slice(_) => return fail("no op of a kernel takes a slice"),
            program::Arg::List(items) => Arg::List(
                items
                    .iter()
                    .map(|item| self.arg(item))
                    .collect::<Result<_>>()?,
            ),
        })
    }

    /// Writes an input that is a run of another one.
    fn write_run(&mut self, run: ValueId, of: ValueId, dim: usize, start: i64) -> Result<()> {
        let value = &self.program.values[run];
        let end = start + value.shape[dim];
        let bounds = [dim as i64, start, end].map(program::Arg::Int);
        let args = std::iter::once(program::Arg::Value(of)).chain(bounds);
        let args = args.map(|arg| self.arg(&arg)).collect::<Result<_>>()?;
        self.create(ops::SLICE, args, IndexMap::new(), &[run], &value.name)?;
        Ok(())
    }
}

fn typed(value: &Value) -> Type {
    Type::Tensor {
        shape: value.shape.clone(),
        dtype: Dtype(value.stored_as.name().into()),
    }
}

/// Puts back what the planner took out of the order and the results still say:
/// moves that a store does, and a cat whose pieces are stored apart.
fn complete(program: &mut Program) {
    let mut missing: Vec<_> = program
        .main()
        .results
        .iter()
        .filter_map(|v| v.id())
        .collect();
    let mut found = vec![];
    while let Some(value) = missing.pop() {
        let Some(op) = program.maker(value) else {
            continue;
        };
        if !program.main().order.contains(&op) {
            found.retain(|&other| other != op);
            found.push(op);
            missing.extend(program[op].operands());
        }
    }
    found.reverse();
    program.main_mut().order.extend(found);
}

/// The views of an op that had a layout: of each value it reads, in order, and
/// of its result.
struct Views {
    operands: Vec<Option<OpId>>,
    result: Option<OpId>,
}

/// Has every op with a layout compute on views in PyTorch's order of dims.
fn separate_layouts(program: &mut Program) -> Result<HashMap<OpId, Views>> {
    let mut views = HashMap::new();
    for id in program.main().order.clone() {
        let Some((stored, computed)) = layout_of(program, id)? else {
            continue;
        };
        let (stored, stored_result) = stored.split_once("->").unwrap_or((&stored, ""));
        let (computed, result) = computed.split_once("->").unwrap_or((&computed, ""));
        let orders: Vec<_> = stored.split(',').zip(computed.split(',')).collect();
        let mut operands = vec![];
        let read = program[id]
            .args
            .values()
            .map(|(name, v)| (name.to_owned(), v));
        for (name, value) in read.collect::<Vec<_>>() {
            let place = OPERANDS.iter().position(|names| names.contains(&&*name));
            let order_of = place.and_then(|place| orders.get(place));
            let one = program.shape(value).iter().all(|&n| n == 1);
            operands.push(match order_of.filter(|(a, b)| a != b && !one) {
                Some((stored, computed)) => {
                    let dims = order(stored, computed, program.shape(value).len())?;
                    let like = program.values[value].clone();
                    let place = program.place(id);
                    Some(permute(program, place, value, like, dims))
                }
                None => None,
            });
        }
        let seen = operands
            .iter()
            .map(|view| view.map(|v| program[v].results[0]));
        let mut seen = seen.collect::<Vec<_>>().into_iter();
        let mut given = program[id].operands().collect::<Vec<_>>().into_iter();
        let op = &mut program[id];
        op.args.replace_values(|| {
            let own = given.next().unwrap_or_default();
            program::Arg::Value(seen.next().flatten().unwrap_or(own))
        });
        for name in TOLD_BY_TYPES {
            op.args.remove(name);
        }
        if LAYOUT_TWINS.contains(&op.target.trim_end_matches(".default")) {
            op.target = op.target.replace("quantized_ops.", "aten.");
        }
        let mut view = None;
        if result != stored_result {
            // What others read is the view of what the op gives now.
            let whole = op.results[0];
            let rank = program.shape(whole).len();
            let mut own = program.values[whole].clone();
            let dims = order(stored_result, result, rank)?;
            own.shape = dims.iter().map(|&dim| own.shape[dim as usize]).collect();
            own.name += "_computed";
            let place = program.place(id) + 1;
            let back = order(result, stored_result, rank)?;
            let like = program.values[whole].clone();
            program.values.push(Value {
                source: Source::Op(id),
                ..own
            });
            let own = program.values.len() - 1;
            program[id].results[0] = own;
            let made = permute(program, place, own, like, back);
            program[made].results[0] = whole;
            program.values[whole].source = Source::Op(made);
            view = Some(made);
        }
        views.insert(
            id,
            Views {
                operands,
                result: view,
            },
        );
    }
    Ok(views)
}

/// Puts a permute of `value` at this place of the order.
fn permute(
    program: &mut Program,
    place: usize,
    value: ValueId,
    like: Value,
    dims: Vec<i64>,
) -> OpId {
    let from = program.shape(value).to_vec();
    let made = Value {
        shape: dims.iter().map(|&dim| from[dim as usize]).collect(),
        name: format!("{}_view", like.name),
        ..like
    };
    let kind = OpKind::Permute {
        order: dims.iter().map(|&dim| dim as usize).collect(),
    };
    let args = Args::positional([
        ("self", program::Arg::Value(value)),
        ("dims", program::Arg::ints(&dims)),
    ]);
    let mut op = Op::new(kind, "aten.permute.default", args);
    op.name.clone_from(&made.name);
    program.insert(place, op, vec![made])
}

/// The orders an op has its operands and result stored in and computes in, as
/// `layouts::of` tells them of a node; None for an op without a layout.
fn layout_of(program: &Program, id: OpId) -> Result<Option<(String, String)>> {
    let op = &program[id];
    let called = op.target.trim_end_matches(".default");
    if !called.starts_with("quantized_ops.") {
        return Ok(None);
    }
    if called.ends_with("_pool2d") {
        return Ok(Some(layouts::POOL_LAYOUTS.map(String::from).into()));
    }
    let default = |name: &str| op.args.schema_default(name);
    let text = |arg: &program::Arg| match arg {
        program::Arg::Text(text) => Some(text.clone()),
        _ => None,
    };
    for name in ["layout", "weight_layout"] {
        // An op that the planner has made does not tell the schema's defaults.
        let known = match &op.kind {
            OpKind::Gemm(gemm) if gemm.linear => Some("xc,kc->xk".to_owned()),
            OpKind::Gemm(_) => Some("xc,ck->xk".to_owned()),
            _ => None,
        };
        let Some(computed) = text(default(name)).or(known) else {
            continue;
        };
        let stored = text(op.args.get(name)).unwrap_or(computed.clone());
        if !matches!(op.kind, OpKind::Conv(_)) {
            return Ok(Some((stored, computed)));
        }
        let dense = op.args.get("groups").int().unwrap_or(1) == 1;
        return layouts::conv_layout(&stored, dense).map(Some);
    }
    Ok(None)
}

/// Lists the views in the passes of the plan, around the op they belong to.
fn list_views(plan: &mut Plan, program: &Program, views: &HashMap<OpId, Views>) -> Result<()> {
    let refuse = |why: Refusal| Error(why.reason);
    let shapes = program
        .main()
        .inputs
        .iter()
        .map(|&v| program.shape(v).to_vec());
    let shapes: Vec<_> = shapes.collect();
    let tiles = plan.buffers.iter().map(|buffer| {
        let sizes = buffer.tile.iter().map(|dim| dim.size);
        sizes.collect::<Vec<_>>()
    });
    let tiles: Vec<_> = tiles.collect();
    for pass in plan.passes.iter_mut() {
        let reads = pass.reads.iter().map(|read| match &read.held {
            Held::Input(input) => shapes[*input].clone(),
            Held::Tile(_, Some(part)) => part.count.to_vec(),
            Held::Tile(buffer, None) => tiles[*buffer].clone(),
        });
        let reads: Vec<_> = reads.collect();
        let mut listed: Vec<PassOp> = vec![];
        // Where the op of each old place stands now.
        let mut places: Vec<u8> = vec![];
        for op in &pass.ops {
            let mut op = *op;
            for operand in op.operands.iter_mut() {
                if let Operand::Made { op, .. } = operand {
                    *op = places[usize::from(*op)];
                }
            }
            let own = op.what.op().and_then(|id| views.get(&id));
            let view = |view: OpId, from: Operand, sizes: Vec<i64>| -> Result<PassOp> {
                Ok(PassOp {
                    what: TileOp::Op(view),
                    operands: Few::collect([from]).map_err(refuse)?,
                    makes: None,
                    sizes: Few::collect(sizes).map_err(refuse)?,
                    placed: Placed::None,
                })
            };
            let permuted = |id: OpId, sizes: &[i64]| -> Vec<i64> {
                match &program[id].kind {
                    OpKind::Permute { order } => order.iter().map(|&dim| sizes[dim]).collect(),
                    _ => sizes.to_vec(),
                }
            };
            let operands = own.map_or(&[][..], |own| &own.operands);
            for (operand, seen) in op.operands.iter_mut().zip(operands) {
                let Some(seen) = *seen else { continue };
                let sizes = match *operand {
                    Operand::None => continue,
                    Operand::Read(read) => reads[usize::from(read)].clone(),
                    Operand::Made { op, .. } => listed[usize::from(op)].sizes.to_vec(),
                };
                listed.push(view(seen, *operand, permuted(seen, &sizes))?);
                *operand = Operand::Made {
                    op: listed.len() as u8 - 1,
                    result: 0,
                };
            }
            if let Some(seen) = own.and_then(|own| own.result) {
                let (sizes, makes) = (op.sizes, op.makes.take());
                let OpKind::Permute { order } = &program[seen].kind else {
                    return fail("a view of a result that is no permute");
                };
                for (place, &dim) in order.iter().enumerate() {
                    op.sizes[dim] = sizes[place];
                }
                listed.push(op);
                let made = Operand::Made {
                    op: listed.len() as u8 - 1,
                    result: 0,
                };
                op = view(seen, made, sizes.to_vec())?;
                op.makes = makes;
            }
            listed.push(op);
            places.push(listed.len() as u8 - 1);
        }
        for write in &mut pass.writes {
            if let Operand::Made { op, .. } = &mut write.what {
                *op = places[usize::from(*op)];
            }
        }
        pass.ops = listed;
    }
    Ok(())
}

/// Has a view tell the dtype its elements are stored in, and the kernel's
/// results those the module has, and so the buffers they are written into:
/// the planner's program can leave out that a value is quantized.
fn tell_stored_dtypes<'a>(
    program: &mut Program,
    plan: &mut Plan,
    given: impl Iterator<Item = &'a Type>,
) {
    let mut told = HashSet::new();
    let results = program.main().results.iter().filter_map(|v| v.id());
    for (result, typ) in results.collect::<Vec<_>>().into_iter().zip(given) {
        let Type::Tensor { dtype, .. } = typ else {
            continue;
        };
        let value = &mut program.values[result];
        if value.stored_as.name() != dtype.0 {
            // The width is what prices need, which have been made.
            let stored_as = program::Dtype::new(&dtype.0, value.stored_as.bits);
            value.stored_as = stored_as.unwrap_or(value.stored_as);
            told.insert(result);
        }
    }
    for id in program.main().order.clone() {
        let op = &program[id];
        if op.kind.computes() || op.kind == OpKind::Cast {
            continue;
        }
        let (Some(source), &[result]) = (op.operands().next(), &op.results[..]) else {
            continue;
        };
        let stored_as = program.values[source].stored_as;
        if program.values[result].stored_as != stored_as {
            program.values[result].stored_as = stored_as;
            told.insert(result);
        }
    }
    let written = plan.passes.iter().flat_map(|pass| {
        let writes = pass.writes.iter();
        writes.filter_map(|write| match write.what {
            Operand::Made { op, result } => {
                let op = &pass.ops[usize::from(op)];
                let own = op
                    .what
                    .op()
                    .map(|id| program[id].results[usize::from(result)]);
                Some((write.into, op.makes.or(own)?))
            }
            _ => None,
        })
    });
    let written: Vec<_> = written.filter(|(_, value)| told.contains(value)).collect();
    for (buffer, value) in written {
        plan.buffers[buffer].stored_as = program.values[value].stored_as;
    }
}
