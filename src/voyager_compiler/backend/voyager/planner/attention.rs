//! Plans a flash attention, a kernel alone (`attention.md`). Its nest is a schedule of its
//! own (`backend/voyager/attention.rs`), so a plan is a tile, how each GEMM runs, and
//! what shares banks. The estimator counts the nest.
use super::matrix::{choose_gemm_unit, FLOATS};
use super::Options;
use crate::backend::voyager::attention::{self, Of};
use crate::backend::voyager::buffers::Array;
use crate::backend::voyager::cost::attention::Step;
use crate::backend::voyager::dialect;
use crate::backend::voyager::estimate::count;
use crate::backend::voyager::hardware::{ceil, lcm, Hardware};
use crate::codegen::bufferize::attention::{
    reads_dots, Attention, Gemm, Tile, Walk, CONTEXT, KEY_GRADIENT, QUERY_GRADIENT,
    RESIDUAL_CONTEXT, RESIDUAL_SCORES, SCORES, SCORES_AGAIN, SCORE_GRADIENT, VALUE_GRADIENT,
};
use crate::codegen::bufferize::{self, Dtypes, Kernel, Kernels, Pieces, Run};
use crate::codegen::ir::module::{Arg, Contents, Dtype, Module, OpId, Result, Type, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views::Move;
use crate::codegen::memory::Widths;
use crate::codegen::plan::{Cost, Few, MatrixOpUnit, Moves, Pad, Part, Stretch};
use crate::codegen::planning::kernel::invalid;
use crate::codegen::planning::moves::{window, Taken};
use crate::codegen::planning::planned::{Found, PlannedKernel};
use crate::codegen::planning::refusal::Refusal;
use indexmap::IndexMap;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

pub const TARGETS: [Target; 4] = [
    ops::ATTENTION,
    ops::ATTENTION_MX,
    ops::ATTENTION_FORWARD,
    ops::ATTENTION_BACKWARD,
];

/// By what an attention and its tile are, the cycles that they take if copies take none.
/// Fusion asks for many kernels of one attention, which differ in the moves of its loads.
pub type UnitCycles = Arc<Mutex<HashMap<String, i64>>>;

/// Whatever the scores are scaled with, their pass takes as long.
const SCALE: f64 = 0.5;

/// A mask of bits.
pub const BITS: &str = "int1";

/// A tile that is not counted yet.
struct Open {
    /// What it costs at least.
    least: Cost,
    /// Its place among all.
    place: usize,
    plan: Attention,
    /// Whether the units were counted alone for `least`.
    is_sharp: bool,
}

/// What all tiles of an attention share.
struct Request<'a> {
    module: &'a Module,
    dtypes: &'a Dtypes,
    widths: &'a Widths,
    hardware: &'a Hardware,
    kernel: OpId,
    /// How many elements of an input and of a result lie together in DRAM (`Options`).
    runs: [&'a [Option<Stretch>]; 2],
    /// Without a tile.
    whole: Attention,
    /// By which GEMM, its rows and its keys.
    gemms: BTreeMap<(usize, i64, i64), std::result::Result<Gemm, Refusal>>,
}

/// What a GEMM of a step multiplies, and what its pass does behind it.
struct Product {
    left: Part,
    right: Part,
    /// The rows of the left factor, what is summed over, and the features of the right one.
    rows: i64,
    sums: i64,
    columns: i64,
    /// Whether the pass multiplies the result with the scale of the scores.
    is_scaled: bool,
    /// The tile of a mask that the pass adds, and its shape.
    mask: Option<(Part, Vec<i64>)>,
    /// The elements that share a scale of its factors; None if they are not quantized.
    block: Option<i64>,
}

/// The best plan of the attention `op`, the only op of a kernel but for moves.
pub fn plan(
    module: Module,
    dtypes: Dtypes,
    widths: &Widths,
    hardware: &Hardware,
    options: &Options,
    [kernel, op]: [OpId; 2],
) -> Found {
    let whole = match read(&module, kernel, op, hardware, options.bool_mask) {
        Ok(whole) => whole,
        Err(refusal) => return (None, vec![(refusal, 1)]),
    };
    let mut request = Request {
        module: &module,
        dtypes: &dtypes,
        widths,
        hardware,
        kernel,
        runs: [&options.input_runs, &options.longest_runs],
        whole,
        gemms: BTreeMap::new(),
    };
    let mut refused: BTreeMap<Refusal, usize> = BTreeMap::new();
    let mut open = vec![];
    for tile in request.tiles(options.tile.as_deref()) {
        for [holds, sums_in_dram] in request.ways(tile) {
            match request.with_tile(tile, holds, sums_in_dram) {
                Ok((plan, least)) => open.push(Open {
                    least,
                    place: open.len(),
                    plan,
                    is_sharp: false,
                }),
                Err(refusal) => *refused.entry(refusal).or_default() += 1,
            }
        }
    }
    // The one that can be the best first: the others may not be worth a count.
    let compare = |one: &Cost, other: &Cost| one.compare(other, options.bytes_a_cycle);
    let mut best: Option<(usize, Cost, Attention)> = None;
    while let Some(first) = (0..open.len()).min_by(|&a, &b| compare(&open[a].least, &open[b].least))
    {
        let mut own = open.swap_remove(first);
        if (best.iter()).any(|(_, cost, _)| compare(&own.least, cost).is_gt()) {
            break;
        }
        let has_rivals = best.is_some() || !open.is_empty();
        if has_rivals && !own.is_sharp {
            // Where it has no count, the one below tells why.
            let cycles = request.units_alone(&own.plan, &options.known).unwrap_or(0);
            own.least.cycles = own.least.cycles.max(cycles);
            own.is_sharp = true;
            open.push(own);
            continue;
        }
        let Open { place, plan, .. } = own;
        match request.count(&plan, false) {
            Ok(cost) => {
                let is_better = |(at, other, _): &(usize, Cost, Attention)| {
                    compare(&cost, other).then(place.cmp(at)).is_lt()
                };
                if best.as_ref().is_none_or(is_better) {
                    best = Some((place, cost, plan));
                }
            }
            Err(refusal) => *refused.entry(refusal).or_default() += 1,
        }
    }
    let planned = best.map(|(_, cost, plan)| PlannedKernel {
        module,
        dtypes,
        made_for: HashMap::new(),
        kernel,
        nest: Kernel::Attention(plan),
        cost,
    });
    (planned, refused.into_iter().collect())
}

/// What the kernel says of its attention, without a tile.
fn read(
    module: &Module,
    kernel: OpId,
    op: OpId,
    hardware: &Hardware,
    has_bits: bool,
) -> std::result::Result<Attention, Refusal> {
    let attention = &module[op];
    let last = module[module[kernel].regions[0]].operations.last();
    // Its nest stores the result once: not a second time either, as for a view that a move and
    // the one that undoes it leave.
    let gives_it_once = |&last: &OpId| {
        let given = module[last].named_values().into_iter();
        given.map(|(_, value)| value).eq(attention.results.clone())
    };
    if !last.is_some_and(gives_it_once) {
        return Err(Refusal::unbuilt("a flash attention whose store moves"));
    }
    let mut operands = BTreeMap::new();
    for (name, value) in attention.named_values() {
        operands.insert(name.to_string(), moved(module, kernel, name, value)?);
    }
    // Codes are summed as whole numbers, but no scores are kept so.
    let sums = &hardware.accumulation_dtype;
    let scores = match FLOATS.contains(&&**sums) {
        true => sums.clone(),
        false => hardware.vector_dtype.clone(),
    };
    let is_quantized = operands.contains_key("query_scale");
    let value = attention.arg::<ValueId>("value").map_err(invalid)?;
    let value = module[value].typ.dtype().map_or("", |dtype| &dtype.0);
    if !is_quantized && !hardware.vector_takes(value) {
        return Err(Refusal::limit(format!(
            "the vector unit does not write probabilities in the {value} of the value"
        )));
    }
    let is_causal: bool = attention.arg("is_causal").map_err(invalid)?;
    let causal_mask = is_causal.then(|| match has_bits {
        true => BITS.into(),
        false => scores.clone(),
    });
    let code = operands.get("weight_code").map(|&(code, _)| code);
    let key_zero = match code.and_then(|code| module.contents(code)) {
        Some(Contents::ZeroAt(zero)) => zero,
        _ => 0,
    };
    let mut whole = Attention {
        op,
        rows: 1,
        keys: 1,
        grid: vec![],
        head: 0,
        columns: 0,
        lanes: hardware.lanes,
        tiles: vec![],
        gemms: vec![],
        scores: Dtype(scores),
        causal_mask: causal_mask.map(Dtype),
        holds_keys: false,
        sums_in_dram: false,
        key_zero,
        prices: vec![],
        operands,
    };
    let walk = Walk {
        from: module,
        plan: &whole,
    };
    let [inputs, outputs] = hardware.array;
    let block = walk.block().map_err(invalid)?.unwrap_or(1);
    let unit = lcm(lcm(inputs, outputs), block);
    let padded = |size| ceil(size, unit) * unit;
    let own = [walk.head(), walk.columns()].map(|size| size.map(padded).map_err(invalid));
    let [head, columns] = own;
    (whole.head, whole.columns) = (head?, columns?);
    let walk = Walk {
        from: module,
        plan: &whole,
    };
    if walk.is_backward() {
        backward_is_built(&walk)?;
    }
    Ok(whole)
}

/// Refuses the backward of an attention that its nest does not write yet.
fn backward_is_built(walk: &Walk) -> std::result::Result<(), Refusal> {
    let plan = walk.plan;
    let unbuilt = |what: &str| Err(Refusal::unbuilt(format!("the backward of {what}")));
    if !plan.operands.contains_key("row_max") {
        return unbuilt("an attention that does not keep its rows' maximum and sum");
    }
    let own = [walk.head(), walk.columns()].map(|size| size.map_err(invalid));
    let [head, columns] = own;
    if (head?, columns?) != (plan.head, plan.columns) {
        return unbuilt("an attention whose heads are padded on chip");
    }
    let tables = ["input_code", "grad_code", "probs_code", "error_code"];
    if tables
        .iter()
        .any(|&table| plan.operands.contains_key(table))
    {
        return unbuilt("an attention on the codes of a table");
    }
    let mut held = vec![
        Part::Output,
        Part::RunningMax,
        Part::RunningSum,
        Part::QueryGradient,
        Part::KeyGradient,
        Part::ValueGradient,
    ];
    held.extend(match walk.is_quantized() {
        true => vec![Part::PlainGradient],
        false => vec![Part::Query, Part::Key, Part::Value, Part::Gradient],
    });
    for part in held {
        if walk.stored_as(part).map_err(invalid)? != plan.scores {
            return unbuilt("an attention that is not kept as its scores are");
        }
    }
    Ok(())
}

/// The tensor around the region that an operand is, and how its loads move it.
fn moved(
    module: &Module,
    kernel: OpId,
    name: &str,
    value: ValueId,
) -> std::result::Result<(ValueId, Option<Moves>), Refusal> {
    let (mut from, mut path) = (value, vec![]);
    while let Some(op) = module.maker(from) {
        if module[op].parent != module[kernel].regions[0] {
            break;
        }
        path.push(op);
        from = module[op].all_input_values()[0];
    }
    if path.is_empty() {
        return Ok((from, None));
    }
    if name.ends_with("mask") {
        return Err(Refusal::unbuilt("a mask that a load moves"));
    }
    let unbuilt =
        |what: &str| Refusal::unbuilt(format!("the {name} of a flash attention behind {what}"));
    let mut path = path.into_iter().rev().peekable();
    let mut shape = module.shape(from);
    let is_view = |op: &OpId| matches!(module.move_of(&module[*op]), Ok(Some(Move::View)));
    while let Some(view) = path.next_if(is_view) {
        shape = module.shape(module[view].results[0]);
    }
    let is_seen_anew = shape != module.shape(from);
    // By dim of the operand, that of the tensor, and what is padded.
    let mut order: Vec<usize> = (0..shape.len()).collect();
    let mut taken: Vec<Taken> = shape.iter().map(|&count| all_of(count)).collect();
    let (mut before, mut fill) = (vec![0; shape.len()], 0.);
    let mut is_padded = false;
    for op in path {
        let given = module.shape(module[op].results[0]);
        match module.move_of(&module[op]).map_err(invalid)? {
            Some(Move::View) if given == module.shape(module[op].all_input_values()[0]) => {}
            Some(Move::Permute(own)) => {
                order = own.iter().map(|&dim| order[dim]).collect();
                before = own.iter().map(|&dim| before[dim]).collect();
            }
            Some(Move::Slice { dim, start, step }) if !is_padded => {
                let own = &mut taken[order[dim]];
                *own = Taken {
                    start: own.start + start * own.step,
                    count: given[dim],
                    step: own.step * step,
                    is_whole: false,
                };
            }
            Some(Move::Pad {
                before: own,
                fill: with,
            }) if !is_padded => {
                (is_padded, before, fill) = (true, own, with);
            }
            _ => return Err(unbuilt(&module[op].target.to_string())),
        }
    }
    let bounds: Vec<i64> = order.iter().map(|&dim| taken[dim].count).collect();
    let is_cut = taken.iter().any(|taken| !taken.is_whole);
    let window = is_cut.then(|| window(taken.into_iter())).transpose()?;
    let pad = Pad {
        before: Few::collect(before)?,
        bounds: Few::collect(bounds)?,
        fill,
    };
    let seen_as = is_seen_anew.then(|| Few::collect(shape.iter().copied()));
    let moves = Moves {
        seen_as: seen_as.transpose()?,
        window,
        order: (!order.is_sorted()).then_some(Few::collect(order)?),
        pad: is_padded.then_some(pad),
        ..Moves::default()
    };
    Ok((from, Some(moves)))
}

fn all_of(count: i64) -> Taken {
    Taken {
        start: 0,
        count,
        step: 1,
        is_whole: true,
    }
}

impl Request<'_> {
    fn walk<'a>(&'a self, plan: &'a Attention) -> Walk<'a> {
        Walk {
            from: self.module,
            plan,
        }
    }

    /// The tiles to try, as rows and keys, or the given one alone.
    fn tiles(&self, given: Option<&[i64]>) -> Vec<[i64; 2]> {
        let shape = |name| self.walk(&self.whole).shape_of(name).unwrap_or(&[0; 3]);
        let (query, key) = (shape("query"), shape("key"));
        let head_rows = query[query.len() - 2];
        let heads = |shape: &[i64]| shape[..shape.len() - 2].iter().product::<i64>().max(1);
        let (rows, keys) = (head_rows * heads(query) / heads(key), key[key.len() - 2]);
        if let Some(&[rows, keys]) = given {
            return vec![[rows, keys]];
        }
        let [inputs, outputs] = self.hardware.array;
        let block = self.walk(&self.whole).block().ok().flatten().unwrap_or(1);
        let unit = lcm(lcm(inputs, outputs), block);
        let sizes = |all: i64| {
            let own = move |&size: &i64| all % size == 0 && (size % unit == 0 || size == all);
            (1..=all).rev().filter(own)
        };
        let mut tiles = vec![];
        for rows in sizes(rows) {
            // The rows of a causal attention lie in one head, those of any other in
            // parts of one or in whole ones.
            let is_even =
                head_rows % rows == 0 || self.whole.causal_mask.is_none() && rows % head_rows == 0;
            if is_even {
                tiles.extend(sizes(keys).map(|keys| [rows, keys]));
            }
        }
        tiles
    }

    /// The ways to keep the keys and the values of a head for a tile: loaded by every
    /// step, or on chip for all the rows of the head. Rows that are one block see each
    /// block of keys once, so there is nothing to keep.
    fn ways_to_hold(&self, [rows, _]: [i64; 2]) -> Vec<bool> {
        let shape = |name| self.walk(&self.whole).shape_of(name).unwrap_or(&[0; 3]);
        let (query, key) = (shape("query"), shape("key"));
        let heads = |shape: &[i64]| shape[..shape.len() - 2].iter().product::<i64>().max(1);
        let rows_of_head = query[query.len() - 2] * heads(query) / heads(key);
        match rows_of_head > rows {
            true => vec![false, true],
            false => vec![false],
        }
    }

    /// The ways to plan a tile: with the keys and the values of a head on chip or not
    /// and, for a backward, with the gradients of both on chip or added up in DRAM.
    fn ways(&self, tile: [i64; 2]) -> Vec<[bool; 2]> {
        let in_dram: &[bool] = match self.walk(&self.whole).is_backward() {
            true => &[false, true],
            false => &[false],
        };
        let held = self.ways_to_hold(tile);
        let all = held
            .iter()
            .flat_map(|&holds| in_dram.iter().map(move |&sums| [holds, sums]));
        all.collect()
    }

    /// The plan of a tile, and what it costs at least.
    ///
    /// * `holds_keys`: whether the keys and the values of a head stay on chip.
    /// * `sums_in_dram`: whether a backward adds up the gradients of both in DRAM.
    fn with_tile(
        &mut self,
        [rows, keys]: [i64; 2],
        holds_keys: bool,
        sums_in_dram: bool,
    ) -> std::result::Result<(Attention, Cost), Refusal> {
        let mut plan = self.whole.clone();
        (plan.rows, plan.keys) = (rows, keys);
        (plan.holds_keys, plan.sums_in_dram) = (holds_keys, sums_in_dram);
        let walk = self.walk(&plan);
        let (query, key) = (walk.shape_of("query"), walk.shape_of("key"));
        let (query, key) = (query.map_err(invalid)?, key.map_err(invalid)?);
        let batch = &key[..key.len() - 2];
        let all = query[..query.len() - 1].iter().product::<i64>() / batch.iter().product::<i64>();
        let keys_of_all = key[key.len() - 2];
        if all % rows != 0 || keys_of_all % keys != 0 {
            return Err(Refusal::limit("a tile that does not divide the attention"));
        }
        plan.grid = [batch, &[all / rows, keys_of_all / keys]].concat();
        let is_backward = self.walk(&plan).is_backward();
        if is_backward && rows % plan.lanes != 0 {
            // Its scores have the rows last, which a vector pass takes in whole vectors.
            return Err(Refusal::unbuilt(
                "the backward of an attention on rows that fill no vector",
            ));
        }
        let block = self.walk(&plan).block().map_err(invalid)?.unwrap_or(1);
        if is_backward && (rows % block != 0 || keys % block != 0) {
            // It quantizes along the rows and along the keys of a tile.
            return Err(Refusal::unbuilt(
                "the backward of an attention on a tile that cuts the blocks of a scale",
            ));
        }
        let has_mask = plan.operands.contains_key("attn_mask");
        if is_backward && has_mask && rows > self.walk(&plan).head_rows().map_err(invalid)? {
            return Err(Refusal::unbuilt(
                "the backward of a masked attention on the rows of several heads",
            ));
        }
        let residual = self.walk(&plan).residual_rows().map_err(invalid)?;
        for part in Part::ALL {
            let slots = self.slots(&plan, part, residual > 0).map_err(invalid)?;
            if slots > 0 {
                let bank = None;
                plan.tiles.push(Tile { part, slots, bank });
            }
        }
        let mut gemms = vec![(SCORES, keys), (CONTEXT, keys)];
        if residual > 0 {
            gemms.extend([(RESIDUAL_SCORES, residual), (RESIDUAL_CONTEXT, residual)]);
        }
        if is_backward {
            gemms = (SCORES_AGAIN..=QUERY_GRADIENT)
                .map(|nth| (nth, keys))
                .collect();
        }
        for (nth, keys) in gemms {
            let known = self.gemms.get(&(nth, rows, keys)).cloned();
            let gemm = match known {
                Some(gemm) => gemm,
                None => {
                    let gemm = self.gemm(&plan, nth, keys);
                    self.gemms.insert((nth, rows, keys), gemm.clone());
                    gemm
                }
            };
            plan.gemms.push(gemm?);
        }
        if is_backward
            && plan
                .gemms
                .iter()
                .any(|gemm| gemm.op.is_none() || gemm.by_dots())
        {
            return Err(Refusal::unbuilt(
                "the backward of an attention whose GEMMs the array does not take",
            ));
        }
        let step = Step {
            walk: self.walk(&plan),
            hardware: self.hardware,
            widths: self.widths,
        };
        let groups = step.place().map_err(invalid)?;
        let groups = groups.ok_or_else(|| Refusal::room("the scratchpad's room"))?;
        let (prices, least) = step.price(&groups).map_err(invalid)?;
        plan.prices = prices;
        for (group, members) in groups.iter().enumerate() {
            for (place, &member) in members.iter().enumerate() {
                plan.tiles[member].bank = Some((group as i64, place as i64));
            }
        }
        Ok((plan, least))
    }

    /// How many slots a tile has; 0 for one that the attention does without.
    fn slots(&self, plan: &Attention, part: Part, is_split: bool) -> Result<i64> {
        let walk = self.walk(plan);
        if walk.is_backward() {
            // Codes come with their scales, and the gradient with what it is itself.
            let coded = i64::from(walk.is_quantized());
            return Ok(match part {
                // What a load brings for the next block of rows or keys beside the passes.
                Part::Query | Part::QuerySwapped | Part::Gradient | Part::GradientSwapped => 2,
                Part::QueryScale | Part::QuerySwappedScale => 2 * coded,
                Part::GradientScale | Part::GradientSwappedScale | Part::PlainGradient => 2 * coded,
                Part::Output | Part::RunningMax | Part::RunningSum => 2,
                Part::Key | Part::KeySwapped | Part::Value if plan.holds_keys => {
                    walk.blocks_of_keys()
                }
                Part::KeyScale | Part::KeySwappedScale | Part::ValueScale if plan.holds_keys => {
                    walk.blocks_of_keys() * coded
                }
                Part::Key | Part::KeySwapped | Part::Value => 2,
                Part::KeyScale | Part::KeySwappedScale | Part::ValueScale => 2 * coded,
                // What it quantizes for the GEMMs of a step.
                Part::ProbabilityCodes | Part::ProbabilityScale => coded,
                Part::ErrorByRows | Part::ErrorByRowsScale => coded,
                Part::ErrorByKeys | Part::ErrorByKeysScale => coded,
                Part::Mask if plan.causal_mask.is_some() => 1 + i64::from(plan.rows != plan.keys),
                Part::Mask if plan.operands.contains_key("attn_mask") => {
                    1 + i64::from(walk.moves_mask()?)
                }
                Part::Scores | Part::Probabilities | Part::ScoreGradient | Part::RowGradient => 1,
                Part::QueryPart | Part::KeyPart | Part::ValuePart => 1,
                // Stored while the next block of rows starts.
                Part::QueryGradient => 2,
                // A block that is being stored while the next step loads its own.
                Part::KeyGradient | Part::ValueGradient => 1 + i64::from(plan.sums_in_dram),
                _ => 0,
            });
        }
        Ok(match part {
            Part::Key if plan.holds_keys => walk.blocks_of_keys(),
            Part::Value if plan.holds_keys => walk.blocks_of_keys(),
            Part::KeyScale if plan.holds_keys => {
                walk.blocks_of_keys() * i64::from(walk.is_quantized())
            }
            Part::ValueScale if plan.holds_keys => {
                walk.blocks_of_keys() * i64::from(walk.is_quantized())
            }
            Part::Query | Part::Key | Part::Value => 2,
            Part::QueryScale | Part::KeyScale | Part::ValueScale | Part::ProbabilityScale => {
                2 * i64::from(walk.is_quantized())
            }
            // Blocks of as many rows as keys meet a causal mask on the diagonal alone,
            // where it is the same for all.
            Part::Mask if plan.causal_mask.is_some() => 1 + i64::from(plan.rows != plan.keys),
            Part::Mask if !plan.operands.contains_key("attn_mask") => 0,
            Part::Mask => 1 + i64::from(walk.moves_mask()?),
            // Those that are neither quantized nor cast lie where the scores do.
            Part::Probabilities => {
                let value = walk.stored_as(Part::Value)?;
                2 * i64::from(walk.is_quantized() || value != plan.scores)
            }
            Part::RunningMax => 3,
            Part::RunningSum | Part::Context | Part::Scores => 2,
            Part::Output | Part::RowTemporary | Part::Alpha => 1,
            // One for the maximum and one for the sum, where a pass has to cast them.
            Part::Statistics => {
                let is_cast = walk.keeps_statistics() && walk.stored_as(part)? != plan.scores;
                2 * i64::from(is_cast)
            }
            _ if !is_split => 0,
            Part::ResidualProbabilities => {
                i64::from(walk.stored_as(Part::ResidualValue)? != plan.scores)
            }
            Part::ResidualScores | Part::ResidualContext | Part::ResidualMax => 1,
            Part::ResidualQuery | Part::ResidualKey | Part::ResidualValue | Part::ResidualMask => 2,
            _ => 0,
        })
    }

    /// Plans a GEMM as a kernel of its own, whole. Units that take one row a tile run
    /// it row by row.
    fn gemm(&self, plan: &Attention, nth: usize, keys: i64) -> std::result::Result<Gemm, Refusal> {
        let planned = self.gemm_of(plan, nth, plan.rows, keys);
        match planned {
            Err(_) if plan.rows > 1 && !self.walk(plan).is_backward() => {
                let gemm = self.gemm_of(plan, nth, 1, keys)?;
                Ok(Gemm {
                    by_rows: true,
                    ..gemm
                })
            }
            planned => planned,
        }
    }

    fn gemm_of(
        &self,
        plan: &Attention,
        nth: usize,
        rows: i64,
        keys: i64,
    ) -> std::result::Result<Gemm, Refusal> {
        let product = self.product(plan, nth, rows, keys).map_err(invalid)?;
        let walk = self.walk(plan);
        let factors = [walk.stored_as(product.left), walk.stored_as(product.right)];
        let [left, right] = factors.map(|dtype| dtype.map_err(invalid));
        let unit = choose_gemm_unit([&left?.0, &right?.0], product.rows, false, self.hardware);
        let Some(unit) = unit else {
            return Err(Refusal::limit("no unit takes the dtypes of an attention"));
        };
        let is_quantized = product.block.is_some();
        let op = match (unit, is_quantized) {
            (Some(MatrixOpUnit::Array), false) => Some(dialect::MATMUL),
            (Some(MatrixOpUnit::Array), true) => Some(dialect::MATMUL_MX),
            (Some(MatrixOpUnit::MatrixVector), false) => Some(dialect::MATVEC),
            (Some(MatrixOpUnit::MatrixVector), true) => Some(dialect::MATVEC_MX),
            (None, false) => None,
            (None, true) => {
                return Err(Refusal::limit(
                    "no GEMM of the vector unit reads scales of blocks",
                ));
            }
        };
        let op = op.map(Target::find).transpose().map_err(invalid)?;
        let (module, dtypes) = self.gemm_module(plan, &product, op).map_err(invalid)?;
        let mut tile = vec![product.rows, product.columns, product.sums];
        if op.is_none() {
            // The loop of a kernel without a matrix op has no dims of one element.
            tile.retain(|&size| size > 1);
        }
        let options = Options {
            tile: Some(tile),
            ..Options::default()
        };
        let (planned, refused) =
            super::plan(&module, &dtypes, self.widths, self.hardware, &options);
        let Some(planned) = planned else {
            let mut refused = refused.into_iter();
            let refused = refused.next().map(|(refusal, _)| refusal);
            return Err(refused.unwrap_or_else(|| Refusal::limit("a GEMM without a plan")));
        };
        let Kernel::Nest(nest) = &planned.nest else {
            return Err(Refusal::invalid("an attention for a GEMM"));
        };
        let &[pass] = &nest.plan.order[..] else {
            return Err(Refusal::unbuilt("a GEMM of an attention in two passes"));
        };
        let pass = &nest.plan.passes[pass];
        Ok(Gemm {
            op,
            mapping: nest.plan.mapping,
            run: Run {
                price: pass.price.clone(),
                slots: 2,
                tile: vec![plan.rows, keys],
                grid: plan.grid.clone(),
            },
            by_rows: false,
        })
    }

    /// What a GEMM of a step multiplies.
    fn factors(&self, plan: &Attention, nth: usize) -> (Part, Part) {
        match nth {
            SCORES => (Part::Query, Part::Key),
            CONTEXT => (self.walk(plan).probabilities(), Part::Value),
            RESIDUAL_SCORES => (Part::ResidualQuery, Part::ResidualKey),
            _ => (Part::ResidualProbabilities, Part::ResidualValue),
        }
    }

    /// The GEMM `nth` of a step, of so many rows and keys.
    fn product(&self, plan: &Attention, nth: usize, rows: i64, keys: i64) -> Result<Product> {
        let walk = self.walk(plan);
        let (head, columns) = (plan.head, plan.columns);
        if walk.is_backward() {
            let mask = match plan.operands.contains_key("attn_mask") {
                _ if plan.causal_mask.is_some() => Some(vec![keys, rows]),
                true => {
                    let [rows, keys] = walk.mask_tile("attn_mask", [rows, keys])?;
                    Some(vec![keys, rows])
                }
                false => None,
            };
            let mask = mask.map(|shape| (Part::Mask, shape));
            // A GEMM on codes reads those of the probabilities and of the scores' gradient.
            let block = walk.block()?;
            let read = |plain, codes| if block.is_some() { codes } else { plain };
            let shares = read(Part::Probabilities, Part::ProbabilityCodes);
            let by_rows = read(Part::Scores, Part::ErrorByRows);
            let by_keys = read(Part::Scores, Part::ErrorByKeys);
            let (left, right, rows, sums, columns) = match nth {
                SCORES_AGAIN => (Part::Key, Part::QuerySwapped, keys, head, rows),
                SCORE_GRADIENT => (Part::Value, Part::GradientSwapped, keys, columns, rows),
                VALUE_GRADIENT => (shares, Part::Gradient, keys, rows, columns),
                KEY_GRADIENT => (by_rows, Part::Query, keys, rows, head),
                _ => (Part::KeySwapped, by_keys, head, keys, rows),
            };
            return Ok(Product {
                left,
                right,
                rows,
                sums,
                columns,
                is_scaled: nth == SCORES_AGAIN,
                mask: mask.filter(|_| nth == SCORES_AGAIN),
                block,
            });
        }
        let (left, right) = self.factors(plan, nth);
        let is_scores = [SCORES, RESIDUAL_SCORES].contains(&nth);
        let (sums, columns) = if is_scores {
            (head, keys)
        } else {
            (keys, columns)
        };
        let mask = match nth {
            SCORES if plan.causal_mask.is_some() => Some((Part::Mask, vec![rows, keys])),
            SCORES if plan.operands.contains_key("attn_mask") => Some((
                Part::Mask,
                walk.mask_tile("attn_mask", [rows, keys])?.to_vec(),
            )),
            RESIDUAL_SCORES => {
                let tile = walk.mask_tile("residual_mask", [rows, keys])?;
                Some((Part::ResidualMask, tile.to_vec()))
            }
            _ => None,
        };
        Ok(Product {
            left,
            right,
            rows,
            sums,
            columns,
            is_scaled: is_scores,
            mask,
            block: self.block_of(plan, nth)?,
        })
    }

    /// The elements that share a scale of its factors; None if they are not quantized.
    fn block_of(&self, plan: &Attention, nth: usize) -> Result<Option<i64>> {
        let is_split = [RESIDUAL_SCORES, RESIDUAL_CONTEXT].contains(&nth);
        Ok(self.walk(plan).block()?.filter(|_| !is_split))
    }

    /// A module with one kernel: a GEMM of a step with its scale and mask.
    ///
    /// * `matrix_op`: the op that computes it; None for the vector unit, which adds the mask in a
    ///   pass of its own.
    fn gemm_module(
        &self,
        plan: &Attention,
        product: &Product,
        matrix_op: Option<Target>,
    ) -> Result<(Module, Dtypes)> {
        let walk = self.walk(plan);
        let quantized = product.block;
        let blocks = |elements| quantized.map_or(elements, |block| ceil(elements, block));
        let (left, right) = (product.left, product.right);
        let weight = |sums, columns| match reads_dots(matrix_op) {
            true => vec![columns, sums],
            false => vec![sums, columns],
        };
        let is_scores = product.is_scaled;
        let (rows, sums, columns) = (product.rows, product.sums, product.columns);
        let (mut m, mut dtypes) = (Module::default(), Dtypes::new());
        let bring = |m: &mut Module, name: &str, shape: Vec<i64>, dtype: Dtype| {
            let typ = Type::Tensor { shape, dtype };
            m.add_parameter(name, typ, None)?;
            let args = vec![Arg::Str(name.into())];
            let made = m.create_node(ops::GET_ATTR, args, IndexMap::new(), vec![], vec![], name)?;
            Result::Ok(m[made].results[0])
        };
        let scores = plan.scores.clone();
        let region = m.create_region(vec![]);
        let outer = m.inserting_at_end(region);
        let factors = [
            bring(&mut m, "left", vec![rows, sums], walk.stored_as(left)?)?,
            bring(
                &mut m,
                "right",
                weight(sums, columns),
                walk.stored_as(right)?,
            )?,
        ];
        let mut named: Vec<(&'static str, Arg)> = vec![];
        if let Some(block) = quantized {
            let scales = [
                ("input_scale", vec![rows, blocks(sums)], Part::QueryScale),
                (
                    "weight_scale",
                    weight(blocks(sums), columns),
                    Part::KeyScale,
                ),
            ];
            for (name, shape, part) in scales {
                let scale = bring(&mut m, name, shape, walk.stored_as(part)?)?;
                named.push((name, Arg::Value(scale)));
            }
            named.push(("block_size", Arg::Int(block)));
            for name in ["input_code", "weight_code"] {
                if let Some(&(code, _)) = plan.operands.get(name) {
                    let Type::Tensor { shape, dtype } = self.module[code].typ.clone() else {
                        continue;
                    };
                    let code = bring(&mut m, name, shape, dtype)?;
                    named.push((name, Arg::Value(code)));
                }
            }
            // Codes stand for numbers that PyTorch holds as floats.
            for value in factors {
                dtypes.insert(m[value].name.clone(), scores.0.clone());
            }
        }
        let mask = product.mask.clone().filter(|_| matrix_op.is_some());
        let mask = match mask {
            Some((part, shape)) => {
                let stored = walk.stored_as(part)?;
                let is_bits = stored.0 == BITS;
                let mask = bring(&mut m, "mask", shape, stored)?;
                let scale = match is_bits {
                    true => Some(bring(&mut m, "mask_scale", vec![], scores.clone())?),
                    false => None,
                };
                Some((mask, scale))
            }
            None => None,
        };
        let shape = vec![rows, columns];
        let typ = Type::Tensor {
            shape: shape.clone(),
            dtype: scores.clone(),
        };
        let body = m.fill(vec![], |m, _| {
            let add = |m: &mut Module, op, args, named, typ: &Type, name: &str| {
                let made = m.create_node(op, args, named, vec![], vec![typ.clone()], name)?;
                Result::Ok((made, Arg::Value(m[made].results[0])))
            };
            let none = IndexMap::new;
            let mut multiplied = vec![];
            let shapes = factors.map(|factor| m[factor].typ.shape());
            let named = named.into_iter().map(|(name, arg)| (name, Of::Fixed(arg)));
            attention::multiply(&mut multiplied, matrix_op, factors, shapes, named.collect());
            let mut made: Vec<Arg> = vec![];
            for (op, operands, named) in multiplied {
                let arg = |of| match of {
                    Of::Tile(value) => Arg::Value(value),
                    Of::Made(nth) => made[nth].clone(),
                    Of::Fixed(arg) => arg,
                };
                let named = named
                    .into_iter()
                    .map(|(name, of)| (name.to_string(), arg(of)));
                let (args, named): (Vec<_>, _) =
                    (operands.into_iter().map(arg).collect(), named.collect());
                let own = Type::Tensor {
                    shape: attention::result_shape(m, op, &args),
                    dtype: scores.clone(),
                };
                made.push(add(m, op, args, named, &own, "gemm")?.1);
            }
            let mut value = made.pop().expect("an op at least");
            if is_scores {
                let args = vec![value, Arg::Float(SCALE)];
                (_, value) = add(m, ops::MUL_SCALAR, args, none(), &typ, "scaled")?;
            }
            if let Some((mask, scale)) = mask {
                let mut mask = Arg::Value(mask);
                if let Some(scale) = scale {
                    let own = Type::Tensor {
                        shape: shape.clone(),
                        dtype: scores.clone(),
                    };
                    let args = vec![mask, Arg::Value(scale)];
                    (_, mask) = add(m, ops::DEQUANTIZE, args, none(), &own, "hidden")?;
                }
                (_, value) = add(m, ops::ADD, vec![value, mask], none(), &typ, "masked")?;
            }
            m.end(ops::YIELD, vec![value])
        })?;
        let kernel = m.create_node(
            ops::KERNEL,
            vec![],
            IndexMap::new(),
            vec![body],
            vec![],
            "kernel",
        )?;
        let result = m[kernel].results[0];
        m.end(ops::RETURN, vec![Arg::Value(result)])?;
        m.inserting_at(outer);
        let name = vec![Arg::Str("gemm".into())];
        m.create_node(
            ops::FUNC,
            name,
            IndexMap::new(),
            vec![region],
            vec![],
            "model",
        )?;
        Ok((m, dtypes))
    }

    /// The cycles of a plan if copies take none, which are the same whatever its loads do.
    fn units_alone(
        &self,
        plan: &Attention,
        known: &UnitCycles,
    ) -> std::result::Result<i64, Refusal> {
        let attention = &self.module[plan.op];
        let typed = |(name, value): (&str, ValueId)| format!("{name}: {}", self.module[value].typ);
        let read: Vec<_> = attention.named_values().into_iter().map(typed).collect();
        let given = attention.args.iter().chain(attention.kwargs.values());
        let given: Vec<_> = given.filter(|arg| arg.values().is_empty()).collect();
        let result = &self.module[attention.results[0]].typ;
        let tile = (plan.rows, plan.keys, plan.holds_keys);
        let key = format!("{} {read:?} {given:?} {result} {tile:?}", attention.target);
        let known = || known.lock().expect("no plan panics");
        if let Some(&cycles) = known().get(&key) {
            return Ok(cycles);
        }
        let cycles = self.count(plan, true)?.cycles;
        known().insert(key, cycles);
        Ok(cycles)
    }

    /// What the estimator counts for a plan.
    fn count(&self, plan: &Attention, copies_are_free: bool) -> std::result::Result<Cost, Refusal> {
        let kernels = Kernels::from([(self.kernel, Kernel::Attention(plan.clone()))]);
        let array = Array {
            module: self.module,
            kernels: &kernels,
        };
        let nest = bufferize::bufferize(self.module, self.dtypes, &kernels, &Pieces::new(), &array);
        let (nest, metadata) = nest.map_err(invalid)?;
        let (widths, hardware) = (self.widths, self.hardware);
        let counted = count(
            nest,
            &metadata,
            widths,
            hardware,
            self.runs,
            copies_are_free,
        );
        let (cycles, dram_bytes) = counted.map_err(invalid)?;
        Ok(Cost { cycles, dram_bytes })
    }
}
