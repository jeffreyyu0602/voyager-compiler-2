//! Flash attention. The builder writes its loop nest by hand; planned are the
//! blocks of query and key rows it steps, the buffers with their banks, and
//! the matmuls of a step as kernels of their own.
use super::search::{solve, Answer, Options};
use super::ways;
use crate::cost::attention::{Buffer, Cost, Part, Product, Step};
use crate::hardware::{ceil, lcm, Hardware};
use crate::plan::Plan;
use crate::program::{Attention, Dtype, Kernel, Program};
use crate::refusal::Refusal;

#[derive(Clone, Debug, PartialEq)]
pub struct AttentionPlan {
    /// Rows of the query and of the key.
    pub tile: [i64; 2],
    /// Steps over the batch dims, the query's blocks and the key's.
    pub grid: Vec<i64>,
    /// The size of a head, padded to whole array units.
    pub head: i64,
    pub buffers: Vec<Buffer>,
    /// The scores and the context, then the same two of a split cache's
    /// residual.
    pub products: Vec<Answer>,
    /// Whether the array also takes the floats the operands' codes stand for.
    pub array_takes_floats: bool,
    pub cost: Cost,
}

/// The tile that moves the fewest bytes among those that take little more than
/// the fastest.
pub fn plan(
    kernel: &Attention,
    products: &[(Program, Kernel)],
    hardware: &Hardware,
) -> Result<AttentionPlan, Refusal> {
    let array_takes_floats = products.iter().all(|(program, _)| {
        let product = &program[program.main().order[0]];
        let mut operands = product.operands().take(2);
        operands.all(|v| hardware.matrix_takes(program.values[v].computed_as.name(), false))
    });
    let mut fits = false;
    let mut plans = vec![];
    for step in steps(kernel, hardware) {
        let mut buffers = buffers(&step);
        if !step.place(&mut buffers) {
            continue;
        }
        fits = true;
        let Some(answers) = plan_products(&step, products)? else {
            continue;
        };
        let costs: Vec<Product> = answers.iter().filter_map(cost_of).collect();
        plans.push(AttentionPlan {
            tile: [step.rows, step.keys],
            grid: step.grid(),
            head: step.head,
            cost: step.price(&buffers, &costs),
            buffers,
            products: answers,
            array_takes_floats,
        });
    }
    let fastest = plans.iter().map(|plan| plan.cost.cycles);
    let slowest = (1. + kernel.tolerance.unwrap_or(0.)) * fastest.fold(f64::INFINITY, f64::min);
    let close = plans.into_iter().filter(|plan| plan.cost.cycles <= slowest);
    let bytes = |plan: &AttentionPlan| kernel.tolerance.map(|_| plan.cost.dram_bytes);
    let best = close.min_by(|a, b| {
        let cycles = a.cost.cycles.total_cmp(&b.cost.cycles);
        bytes(a).cmp(&bytes(b)).then(cycles)
    });
    best.ok_or_else(|| {
        Refusal::limit(if fits {
            "no tiling of its products maps on chip"
        } else {
            "no tiling of its operands fits the scratchpad"
        })
    })
}

/// The tiles worth trying, the largest first: whole array units and blocks,
/// and whole heads where a row must know its place in one.
fn steps<'a>(kernel: &'a Attention, hardware: &'a Hardware) -> impl Iterator<Item = Step<'a>> {
    let [inputs, outputs] = hardware.array;
    let unit = inputs.max(outputs);
    let whole = lcm(inputs, outputs);
    let head = ceil(kernel.head, whole) * whole;
    let block = kernel.block.unwrap_or(1);
    let heads = kernel.query_rows;
    let divisors = move |length: i64| {
        let sizes = (1..=length).rev().filter(move |size| length % size == 0);
        sizes.filter(move |size| size % unit == 0 || *size == length)
    };
    let in_head = kernel.causal_mask.is_some() || kernel.transposed;
    let rows = divisors(kernel.rows).filter(move |rows| {
        (!in_head || heads % rows == 0)
            && (!kernel.whole_heads || heads % rows == 0 || rows % heads == 0)
    });
    rows.flat_map(move |rows| {
        let keys = divisors(kernel.key_rows).filter(move |keys| keys % block == 0);
        keys.map(move |keys| Step {
            kernel,
            hardware,
            rows,
            keys,
            head,
        })
    })
}

/// The tiles a step keeps on chip, as the loop nest names them.
fn buffers(step: &Step) -> Vec<Buffer> {
    let (kernel, operands) = (step.kernel, &step.kernel.operands);
    let (rows, keys, head) = (step.rows, step.keys, step.head);
    let scores = kernel.scores;
    let mut buffers = vec![];
    let mut add = |part, elements: i64, dtype: Dtype, slots| {
        buffers.push(Buffer {
            part,
            bytes: step.hardware.allocation(elements, dtype.bits.into()),
            slots,
            bank_group: None,
        })
    };
    add(Part::Query, rows * head, operands.query.stored_as, 2);
    add(Part::Key, head * keys, operands.key.stored_as, 2);
    add(Part::Value, keys * head, operands.value.stored_as, 2);
    let blocks = |elements| kernel.block.map_or(0, |block| ceil(elements, block));
    for (part, scale, elements) in [
        (Part::QueryScale, &operands.query_scale, rows * blocks(head)),
        (Part::KeyScale, &operands.key_scale, blocks(head) * keys),
        (Part::ValueScale, &operands.value_scale, blocks(keys) * head),
    ] {
        if let Some(scale) = scale {
            add(part, elements, scale.stored_as, 2);
        }
    }
    if let Some(mask) = &operands.attn_mask {
        let slots = 1 + i64::from(step.moves_mask(mask));
        add(Part::Mask, rows * keys, mask.stored_as, slots);
    } else if let Some(dtype) = kernel.causal_mask {
        add(Part::Mask, rows * keys, dtype, 2);
    }
    add(Part::Output, rows * kernel.head, kernel.output, 1);
    add(Part::RunningMax, rows, scores, 3);
    add(Part::RunningSum, rows, scores, 2);
    add(Part::Context, rows * head, scores, 2);
    add(Part::Scores, rows * keys, scores, 2);
    if let Some(dtype) = kernel.probabilities() {
        add(Part::Probabilities, rows * keys, dtype, 2);
    }
    if let Some(scale) = &operands.query_scale {
        let elements = rows * blocks(keys);
        add(Part::ProbabilityScale, elements, scale.stored_as, 2);
    }
    add(Part::RowTemporary, rows, scores, 1);
    add(Part::Alpha, rows, scores, 1);
    let residual = kernel.residual_rows();
    if let (Some(query), Some(key), Some(value)) = (
        &operands.query_residual,
        &operands.key_residual,
        &operands.value_residual,
    ) {
        add(Part::ResidualQuery, rows * head, query.stored_as, 2);
        add(Part::ResidualKey, head * residual, key.stored_as, 2);
        add(Part::ResidualValue, residual * head, value.stored_as, 2);
        if let Some(mask) = &operands.residual_mask {
            add(Part::ResidualMask, rows * residual, mask.stored_as, 2);
        }
        add(Part::ResidualScores, rows * residual, scores, 1);
        if value.stored_as != scores {
            let dtype = value.stored_as;
            add(Part::ResidualProbabilities, rows * residual, dtype, 1);
        }
        add(Part::ResidualContext, rows * head, scores, 1);
        add(Part::ResidualMax, rows, scores, 1);
    }
    buffers
}

/// The plans of the matmuls of a step; None when one of them does not run in
/// one step or row by row.
fn plan_products(
    step: &Step,
    products: &[(Program, Kernel)],
) -> Result<Option<Vec<Answer>>, Refusal> {
    let residual = step.kernel.residual_rows();
    let sizes = [step.keys, residual]
        .into_iter()
        .flat_map(|keys| [(step.head, keys), (keys, step.head)]);
    let options = Options {
        tolerance: step.kernel.tolerance,
        pinned: None,
    };
    let mut answers = vec![];
    for ((program, kernel), (reduction, columns)) in products.iter().zip(sizes) {
        let block = step.kernel.block.unwrap_or(1);
        let program = resized(program, [step.rows, reduction, columns], block);
        let mut ways = ways(&program, kernel, step.hardware)?;
        for way in ways.iter_mut().filter(|way| way.is_mapped()) {
            way.limits.multiples = way.space.lengths.clone();
        }
        let answer = solve(ways, step.hardware, &options)?;
        if cost_of(&answer).is_none() {
            return Ok(None);
        }
        answers.push(answer);
    }
    Ok(Some(answers))
}

/// The matmul of `[rows, reduction]` and `[reduction, columns]` elements.
fn resized(program: &Program, [rows, reduction, columns]: [i64; 3], block: i64) -> Program {
    let mut program = program.clone();
    let blocks = ceil(reduction, block);
    let op = &program[program.main().order[0]];
    let mut shapes: Vec<_> = op
        .args
        .values()
        .filter_map(|(name, value)| {
            Some(match name {
                "self" => (value, [rows, reduction]),
                "other" => (value, [reduction, columns]),
                "input_scale" => (value, [rows, blocks]),
                "weight_scale" => (value, [blocks, columns]),
                _ => return None,
            })
        })
        .collect();
    shapes.push((op.results[0], [rows, columns]));
    for (value, shape) in shapes {
        program.values[value].shape = shape.to_vec();
    }
    program
}

/// What the matmul of a step costs, None when its plan cuts more than rows.
pub fn cost_of(answer: &Answer) -> Option<Product> {
    let (_, plan): &(Program, Plan) = answer.winner.as_ref()?;
    let steps = |axis| plan.count(plan.loops_of(axis));
    let rows = plan.tile.len() - 3;
    if steps(rows + 1) > 1 || steps(rows + 2) > 1 || steps(rows) > 1 && plan.tile[rows] > 1 {
        return None;
    }
    let price = &plan.passes[*plan.order.first()?].price;
    Some(Product {
        cycles: steps(rows) * (price.fill + price.span + price.tail),
        by_rows: steps(rows) > 1,
        price: *price,
    })
}
