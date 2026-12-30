//! A `block_gemm`, the experts of a layer: blocks of rows, each times the weight of one
//! expert (`planner/README.md`, section 3). It is planned as the matrix op of one block, which the
//! program runs as often as there are blocks.
use super::{search, Options};
use crate::backend::trainium::cost;
use crate::backend::trainium::dialect::targets;
use crate::backend::trainium::hardware::Hardware;
use crate::codegen::bufferize::{Block, Dtypes, Kernel as Nest};
use crate::codegen::ir::module::{Arg, Module, OpId, Result, Type, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::memory::Widths;
use crate::codegen::plan::ceil;
use crate::codegen::planning::edges::Edits;
use crate::codegen::planning::kernel::{invalid, Kernel};
use crate::codegen::planning::planned::{self, Found, PlannedKernel};
use crate::codegen::planning::refusal::Refusal;
use indexmap::IndexMap;
use std::collections::HashMap;

/// `kernel`: that of the block_gemm `op`.
pub fn plan(
    module: &Module,
    dtypes: &Dtypes,
    widths: &Widths,
    hardware: &Hardware,
    options: &Options,
    [kernel, op]: [OpId; 2],
) -> Found {
    // The op and what ends the kernel.
    if module[module[kernel].regions[0]].operations.len() > 2 {
        return planned::refused(Refusal::limit(
            "rows are gathered and scattered as they lie",
        ));
    }
    let results = module[kernel].results.len();
    let (block, held, own) = match block_of(module, dtypes, op, results) {
        Ok(block) => block,
        Err(error) => return planned::refused(invalid(error)),
    };
    let search = |kernel: Kernel<'_>| search(kernel, hardware, options);
    let edits = Edits {
        cuts_cats: false,
        repeats_ahead: true,
    };
    let (found, refused) = planned::plan(&block, &held, widths, hardware, own, edits, search);
    let Some(PlannedKernel {
        module: block,
        kernel: own,
        nest: Nest::Nest(planned),
        cost,
        ..
    }) = found
    else {
        return (None, refused);
    };
    let shape = |name| {
        let value = module[op].arg::<ValueId>(name);
        value.map(|value| module.shape(value))
    };
    let sizes = shape("input")
        .and_then(|input| Ok((input[0], shape("weight")?[0], shape("block_rows")?[1])));
    let priced = sizes.map_err(invalid).and_then(|(rows, experts, size)| {
        if size > rows {
            return Err(Refusal::unbuilt("a block of more rows than there are"));
        }
        let blocks = expected_blocks(rows, experts, size);
        let cost = cost::of_blocks(&planned.plan, cost, [rows, size], blocks, hardware)?;
        Ok((cost, blocks))
    });
    let (cost, blocks) = match priced {
        Ok(priced) => priced,
        Err(refusal) => return planned::refused(refusal),
    };
    let nest = Nest::Scheduled {
        op,
        tile: planned.plan.tile.to_vec(),
        grid: vec![blocks.ceil() as i64],
        block: Some(Box::new(Block {
            module: block,
            dtypes: held,
            kernel: own,
            planned,
        })),
    };
    let planned = PlannedKernel {
        module: module.clone(),
        dtypes: dtypes.clone(),
        made_for: HashMap::new(),
        kernel,
        nest,
        cost,
    };
    (Some(planned), refused)
}

/// The module of one block, what holds its values in PyTorch, and its kernel: the rows of the
/// block times a weight, which it gives so many times.
fn block_of(
    module: &Module,
    dtypes: &Dtypes,
    op: OpId,
    results: usize,
) -> Result<(Module, Dtypes, OpId)> {
    let shape_of = |name| Ok(module.shape(module[op].arg(name)?).to_vec());
    let dtype_of =
        |name| -> Result<Type> { Ok(module[module[op].arg::<ValueId>(name)?].typ.clone()) };
    let (rows, weight): (Vec<i64>, Vec<i64>) = (shape_of("block_rows")?, shape_of("weight")?);
    let of_shape = |mut typ: Type, own: Vec<i64>| {
        if let Type::Tensor { shape, .. } = &mut typ {
            *shape = own;
        }
        typ
    };
    let types = [
        (
            "block",
            of_shape(dtype_of("input")?, vec![rows[1], weight[1]]),
        ),
        (
            "weight",
            of_shape(dtype_of("weight")?, weight[1..].to_vec()),
        ),
    ];
    let result = module[module[op].results[0]].typ.clone();
    let result = of_shape(result, vec![rows[1], weight[2]]);

    let mut m = Module::default();
    let region = m.create_region(vec![]);
    let outer = m.inserting_at_end(region);
    let mut factors = vec![];
    let mut held = Dtypes::new();
    let mut holds = |m: &Module, value: ValueId, input: &str| -> Result<()> {
        let given: ValueId = module[op].arg(input)?;
        if let Some(own) = dtypes.get(&module[given].name) {
            held.insert(m[value].name.clone(), own.clone());
        }
        Ok(())
    };
    for ((name, typ), input) in types.into_iter().zip(["input", "weight"]) {
        m.add_parameter(name, typ, None)?;
        let args = vec![Arg::Str(name.into())];
        let made = m.create_node(ops::GET_ATTR, args, IndexMap::new(), vec![], vec![], name)?;
        holds(&m, m[made].results[0], input)?;
        factors.push(Arg::Value(m[made].results[0]));
    }
    let body = m.fill(vec![], |m, _| {
        // The rows come one a partition, and the matmul sums over the partitions.
        let order = Arg::List(vec![Arg::Int(1), Arg::Int(0)]);
        let args = vec![factors[0].clone(), order];
        let mut turned = m.types_of([&factors[0]]);
        if let Type::Tensor { shape, .. } = &mut turned[0] {
            shape.reverse();
        }
        let none = IndexMap::new();
        let made = m.create_node(ops::PERMUTE, args, none.clone(), vec![], turned, "turned")?;
        holds(m, m[made].results[0], "input")?;
        let factors = vec![Arg::Value(m[made].results[0]), factors[1].clone()];
        let target = targets().matmul;
        let made = m.create_node(target, factors, none, vec![], vec![result], "matrix_op")?;
        m.end(ops::YIELD, vec![Arg::Value(m[made].results[0]); results])
    })?;
    let kernel = m.create_node(
        ops::KERNEL,
        vec![],
        IndexMap::new(),
        vec![body],
        vec![],
        "blocks",
    )?;
    let given = m[kernel].results.iter().map(|&value| Arg::Value(value));
    m.end(ops::RETURN, given.collect())?;
    m.inserting_at(outer);
    let name = vec![Arg::Str("block".into())];
    m.create_node(
        ops::FUNC,
        name,
        IndexMap::new(),
        vec![region],
        vec![],
        "model",
    )?;
    Ok((m, held, kernel))
}

/// How many blocks of so many rows are expected: those that random routing gives, but no
/// fewer than an even spread, since a token's rows go to different experts.
fn expected_blocks(rows: i64, experts: i64, size: i64) -> f64 {
    let busy = rows.min(experts);
    let even = busy * ceil(ceil(rows, busy), size);
    random_blocks(rows, experts, size).max(even as f64)
}

/// The same if each row goes to any expert: the rows of each are distributed binomially.
fn random_blocks(rows: i64, experts: i64, size: i64) -> f64 {
    let share = 1. / experts as f64;
    if experts == 1 {
        return (rows as f64 / size as f64).ceil();
    }
    let mut log = rows as f64 * (-share).ln_1p();
    let mut blocks = 0.;
    for own in 1..=rows {
        log += ((rows - own + 1) as f64 / own as f64 * share / (1. - share)).ln();
        blocks += log.exp() * (own as f64 / size as f64).ceil();
    }
    experts as f64 * blocks
}
