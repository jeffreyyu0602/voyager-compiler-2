//! What the reports say of a plan (rule 9.2): the tile and place of each buffer, and the
//! passes with the steps they run on.
use super::commit::is_move;
use crate::codegen::backend::{Planned, Tiling};
use crate::codegen::bufferize::attention::{self, Attention, Walk};
use crate::codegen::bufferize::{tile_and_grid, Kernel, Planned as Nest};
use crate::codegen::ir::module::{OpId, Result, ValueId};
use crate::codegen::plan::{
    Buffer, BufferId, Condition, Held, Loops, MatrixOpUnit, Operand, Pass, Plan, Read, Steps,
    Table, Test, Units,
};
use indexmap::IndexMap;
use serde::{Serialize, Serializer};
use std::collections::HashMap;

/// Something of each buffer, by its name and in the order of the buffers.
type ByName<T> = Vec<(String, T)>;

fn as_map<T: Serialize, S: Serializer>(
    entries: &ByName<T>,
    to: S,
) -> std::result::Result<S::Ok, S::Error> {
    to.collect_map(entries.iter().map(|(name, entry)| (name, entry)))
}

#[derive(Serialize)]
pub struct PlanTable {
    /// The steps along each axis, and those of the nest.
    pub grid: Vec<i64>,
    pub steps: i64,
    #[serde(serialize_with = "as_map")]
    pub tile_sizes: ByName<Vec<i64>>,
    #[serde(serialize_with = "as_map")]
    pub buffers: ByName<BufferEntry>,
    /// The buffers that share banks; None in a build without banks.
    pub bank_groups: Option<Vec<Vec<String>>>,
    #[serde(serialize_with = "as_map")]
    pub slots: ByName<i64>,
    pub passes: Vec<PassEntry>,
}

#[derive(Serialize)]
pub struct BufferEntry {
    kind: &'static str,
    /// The dtype arithmetic on it uses, and the stored one if that is another.
    dtype: String,
    logical_dtype: Option<String>,
}

#[derive(Serialize)]
pub struct PassEntry {
    pub units: String,
    pub runs_when: String,
    pub count: i64,
    /// But the moves.
    pub ops: Vec<String>,
    reads: Vec<String>,
    writes: Vec<String>,
}

impl PlanTable {
    /// * `names`: what the program calls an op or value of the plan.
    pub fn new(planned: &Planned, names: &HashMap<String, String>) -> Result<Self> {
        match &planned.nest {
            Kernel::Nest(nest) => Ok(Self::of_nest(planned, nest, names)),
            Kernel::Attention(plan) => Self::of_attention(planned, plan),
            // Only its backend knows the passes of its schedule.
            Kernel::Scheduled { tile, grid, .. } => Ok(Self {
                grid: grid.clone(),
                steps: grid.iter().product(),
                tile_sizes: vec![("tile".to_string(), tile.clone())],
                buffers: vec![],
                bank_groups: None,
                slots: vec![],
                passes: vec![],
            }),
        }
    }

    /// The passes of a flash attention differ from step to step, so none are listed.
    fn of_attention(planned: &Planned, plan: &Attention) -> Result<Self> {
        let walk = Walk {
            from: &planned.module,
            plan,
        };
        let name = |tile: &attention::Tile| tile.part.name().to_string();
        let mut groups: IndexMap<i64, Vec<String>> = IndexMap::new();
        for tile in &plan.tiles {
            let banks = tile.bank.map(|(group, _)| group);
            groups
                .entry(banks.unwrap_or_default())
                .or_default()
                .push(name(tile));
        }
        let has_banks = plan.tiles.iter().all(|tile| tile.bank.is_some());
        let sizes = |tile: &attention::Tile| Ok((name(tile), walk.tile_size(tile.part)?.to_vec()));
        Ok(Self {
            grid: plan.grid.clone(),
            steps: walk.steps()?,
            tile_sizes: plan.tiles.iter().map(sizes).collect::<Result<_>>()?,
            buffers: vec![],
            bank_groups: has_banks.then(|| groups.into_values().collect()),
            slots: plan
                .tiles
                .iter()
                .map(|tile| (name(tile), tile.slots))
                .collect(),
            passes: vec![],
        })
    }

    fn of_nest(planned: &Planned, nest: &Nest, names: &HashMap<String, String>) -> Self {
        let plan = &nest.plan;
        let called = buffer_names(planned, nest, names);
        let name = |id: BufferId| called[id].clone();
        let op_name = |op: OpId| {
            let own = &planned.module[op].name;
            names.get(own).unwrap_or(own).clone()
        };
        let buffers = || plan.buffers.iter().enumerate();
        let entry = |pass: &Pass| {
            let ops = pass.ops.iter().filter_map(|op| op.what.op());
            let ops = ops.filter(|&op| !is_move(&planned.module, op));
            let reads = pass.reads.iter().filter_map(|read| match read.held {
                Held::Tile(id, _) => Some(name(id)),
                Held::Input(_) => None,
            });
            PassEntry {
                units: units_name(pass.units),
                runs_when: phrase(plan, &pass.on),
                count: plan.times(&pass.on),
                ops: ops.map(op_name).collect(),
                reads: reads.collect(),
                writes: pass.writes.iter().map(|write| name(write.into)).collect(),
            }
        };
        let sizes = |buffer: &Buffer| buffer.tile.iter().map(|dim| dim.size).collect();
        Self {
            grid: tile_and_grid(plan, &nest.axes).1,
            steps: plan.steps(),
            tile_sizes: buffers().map(|(id, own)| (name(id), sizes(own))).collect(),
            buffers: buffers()
                .map(|(id, _)| (name(id), BufferEntry::new(planned, nest, id)))
                .collect(),
            bank_groups: bank_groups(plan, name),
            slots: buffers().map(|(id, own)| (name(id), own.slots)).collect(),
            passes: plan
                .order
                .iter()
                .map(|&id| entry(&plan.passes[id]))
                .collect(),
        }
    }
}

impl BufferEntry {
    fn new(planned: &Planned, nest: &Nest, id: BufferId) -> Self {
        let plan = &nest.plan;
        let stored = plan.buffers[id].stored_as.name();
        let input = loaded(plan, id).map(|tensor| nest.inputs[tensor]);
        let value = input.or_else(|| written(planned, plan, id));
        let held = value.and_then(|value| planned.dtypes.get(&planned.module[value].name));
        let held = held.map_or(stored, |held| held);
        Self {
            kind: match (saved(plan, id), loaded(plan, id)) {
                (Some(_), _) => "output",
                (None, Some(_)) => "input",
                (None, None) => "scratch",
            },
            dtype: held.to_string(),
            logical_dtype: (held != stored).then(|| stored.to_string()),
        }
    }
}

/// The input that loads fill a buffer with, whole or part by part.
fn loaded(plan: &Plan, id: BufferId) -> Option<usize> {
    let parts = plan.passes.iter().flat_map(|pass| &pass.loads);
    let mut parts = parts.filter(|part| part.buffer == id);
    let whole = plan.buffers[id].load.as_ref();
    whole
        .or_else(|| parts.next().map(|part| &part.copy))
        .map(|copy| copy.tensor)
}

/// The result that a buffer is stored as, whole or part by part.
fn saved(plan: &Plan, id: BufferId) -> Option<usize> {
    let parts = plan.passes.iter().flat_map(|pass| &pass.stores);
    let mut parts = parts.filter(|part| part.buffer == id);
    let whole = plan.buffers[id].store.as_ref();
    whole
        .or_else(|| parts.next().map(|part| &part.copy))
        .map(|copy| copy.tensor)
}

/// The value that a pass writes into a buffer.
fn written(planned: &Planned, plan: &Plan, id: BufferId) -> Option<ValueId> {
    let passes = plan.passes.iter();
    let mut writes = passes.flat_map(|pass| pass.writes.iter().map(move |write| (pass, write)));
    let (pass, write) = writes.find(|(_, write)| write.into == id)?;
    let Operand::Made { op, result } = write.what else {
        return None;
    };
    let made = &pass.ops[usize::from(op)];
    let own = made.what.op().map(|op| &planned.module[op].results);
    let own = own.and_then(|results| results.get(usize::from(result)).copied());
    made.makes.or(own)
}

/// What the buffers are called, each another name: an input as the program calls it, a
/// result `out`, a table of a unit as the unit does, the others `s1`, `s2`.
fn buffer_names(planned: &Planned, nest: &Nest, names: &HashMap<String, String>) -> Vec<String> {
    let plan = &nest.plan;
    let count = (0..plan.buffers.len())
        .filter_map(|id| saved(plan, id))
        .max();
    let tables = plan.passes.iter().flat_map(|pass| &pass.scratch);
    let tables: HashMap<BufferId, Table> = tables.map(|&(table, id)| (id, table)).collect();
    let mut called: Vec<String> = vec![];
    let mut others = 0;
    for id in 0..plan.buffers.len() {
        let name = match (saved(plan, id), loaded(plan, id), tables.get(&id)) {
            (Some(_), ..) if count == Some(0) => "out".into(),
            (Some(result), ..) => format!("out{result}"),
            (_, Some(input), _) => {
                let own = &planned.module[nest.inputs[input]].name;
                names.get(own).unwrap_or(own).clone()
            }
            (.., Some(table)) => table.name().into(),
            _ => {
                others += 1;
                format!("s{others}")
            }
        };
        let is_free = |name: &String| !called.contains(name);
        let numbered = (1..).map(|nth| format!("{name}_{nth}"));
        let mut free = [name.clone()].into_iter().chain(numbered).filter(is_free);
        called.push(free.next().expect("one number is free"));
    }
    called
}

fn bank_groups(plan: &Plan, name: impl Fn(BufferId) -> String) -> Option<Vec<Vec<String>>> {
    let mut groups: IndexMap<usize, Vec<String>> = IndexMap::new();
    for (id, buffer) in plan.buffers.iter().enumerate() {
        groups.entry(buffer.bank_group?).or_default().push(name(id));
    }
    Some(groups.into_values().collect())
}

fn units_name(units: Units) -> String {
    let matrix_op = units.matrix_op.map(|unit| match unit {
        MatrixOpUnit::Array => "matrix",
        MatrixOpUnit::MatrixVector => "mvm",
    });
    let sparse = units.sparse.then_some("spmm");
    let vector = units.vector.then_some("vector");
    let names: Vec<_> = [matrix_op, sparse, vector].into_iter().flatten().collect();
    match names.is_empty() {
        true => "host".into(),
        false => names.join("+"),
    }
}

/// On which steps something happens, in words.
fn phrase(plan: &Plan, steps: &Steps) -> String {
    let mut phrases: Vec<String> = vec![];
    let mut told: Vec<Loops> = vec![];
    for condition in steps.iter() {
        if !told.contains(&condition.loops) {
            told.push(condition.loops);
            let own: Vec<_> = steps
                .iter()
                .filter(|c| c.loops == condition.loops)
                .collect();
            phrases.extend(phrase_of(plan, condition.loops, &own));
        }
    }
    match phrases.is_empty() {
        true => "every step".into(),
        false => phrases.join(" and "),
    }
}

/// The same for the conditions on the same loops; None if they always hold.
fn phrase_of(plan: &Plan, loops: Loops, tests: &[&Condition]) -> Option<String> {
    let last = plan.count(loops) - 1;
    let holds = |index| tests.iter().all(|condition| condition.test.holds(index));
    if (0..=last).all(holds) {
        return None;
    }
    let is_whole_nest = plan.count(loops) == plan.steps();
    let mut axes: Vec<usize> = loops.iter().map(|place| plan.loops[place].axis).collect();
    axes.dedup();
    let which = match (is_whole_nest, stepping(plan, loops) == reduction(plan)) {
        (true, _) => String::new(),
        (_, true) => "K ".into(),
        _ => match axes[..] {
            [dim] => format!("dim {dim} "),
            ref dims => {
                let dims: Vec<_> = dims.iter().map(usize::to_string).collect();
                format!("dims ({}) ", dims.join(", "))
            }
        },
    };
    let of_what = if is_whole_nest { "" } else { " of each tile" };
    let but = |ends: &str| format!("every {which}step but the {ends}{of_what}");
    let mut tested: Vec<Test> = tests.iter().map(|condition| condition.test).collect();
    tested.sort_by_key(|test| matches!(test, Test::Below(_)));
    Some(match tested[..] {
        [Test::Is(0)] => format!("first {which}step{of_what}"),
        [Test::Is(n)] if n == last => format!("last {which}step{of_what}"),
        [Test::Above(0)] => but("first"),
        [Test::Above(0), Test::Below(n)] if n == last => but("first and last"),
        [Test::Below(n)] if n == last => but("last"),
        _ => {
            let test = |condition: &&Condition| match condition.test {
                Test::Is(n) => format!("== {n}"),
                Test::Above(n) => format!("> {n}"),
                Test::Below(n) => format!("< {n}"),
                Test::Starts(n) => format!("% {n} == 0"),
            };
            let index: Vec<_> = axes.iter().map(|dim| dim.to_string()).collect();
            let tests: Vec<_> = tests.iter().map(test).collect();
            format!("index[{}] {}", index.join(", "), tests.join(" and "))
        }
    })
}

/// The loops over the rounds of the matrix op: those that its second operand follows and
/// nothing does that the kernel makes of it and stores.
fn reduction(plan: &Plan) -> Loops {
    let followed = |id: BufferId| {
        let dims = plan.buffers[id].tile.iter();
        dims.fold(Loops::default(), |all, dim| all.with(dim.loops))
    };
    let tile = |read: &Read| match read.held {
        Held::Tile(id, _) => Some(id),
        Held::Input(_) => None,
    };
    let passes = || plan.order.iter().map(|&id| &plan.passes[id]);
    let first = passes().find(|pass| pass.units.matrix_op.is_some());
    let weight = first.and_then(|pass| tile(pass.reads.get(1)?));
    let mut made: Vec<BufferId> = vec![];
    for pass in passes() {
        let mut reads = pass.reads.iter().filter_map(tile);
        if pass.units.matrix_op.is_some() || reads.any(|id| made.contains(&id)) {
            made.extend(pass.writes.iter().map(|write| write.into));
        }
    }
    made.retain(|&id| plan.buffers[id].store.is_some());
    let stored = made.into_iter().map(followed);
    let stored = stored.fold(Loops::default(), Loops::with);
    let read = weight.map_or(Loops::default(), followed);
    let rounds = read.iter().filter(|&dim| !stored.contains(dim));
    let rounds = rounds.fold(Loops::default(), |all, dim| all.with(Loops::one(dim)));
    stepping(plan, rounds)
}

/// Those of some loops that take more than one step.
fn stepping(plan: &Plan, loops: Loops) -> Loops {
    let several = loops.iter().filter(|&dim| plan.loops[dim].steps > 1);
    several.fold(Loops::default(), |all, dim| all.with(Loops::one(dim)))
}

/// How a plan cuts its kernel (9.3).
pub fn tiling(planned: &Planned) -> Tiling {
    let Kernel::Nest(nest) = &planned.nest else {
        return Tiling::Attention;
    };
    let plan = &nest.plan;
    let (tile_sizes, grid) = tile_and_grid(plan, &nest.axes);
    if let Some(mapping) = plan.mapping {
        return Tiling::Matrix {
            tile_sizes,
            grid,
            loop_orders: mapping.orders,
            loop_blockings: mapping.blocks,
            loop_partitionings: mapping.arrays,
        };
    }
    Tiling::Grid { tile_sizes, grid }
}
