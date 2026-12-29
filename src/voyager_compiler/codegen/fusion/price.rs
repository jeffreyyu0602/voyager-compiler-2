//! What a kernel costs, or why some ops cannot be one, and which way to go on is
//! the cheapest.
use super::check::check;
use super::choose::{choose, Rule};
use super::extract::{extract, Stack, Trial};
use super::groups::{Group, Groups, KernelId};
use super::lift::lift;
use super::shape::shape;
use super::stack::stack;
use super::{Check, Refusal};
use crate::codegen::backend::{Backend, Block, Outliers, PlanOptions, Planned, Rows};
use crate::codegen::ir::interpret::Dtypes;
use crate::codegen::ir::module::{Contents, Module, OpId, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::plan::Cost;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::iter::Sum;
use std::ops::Add;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

type Answer = Result<Cost, Refusal>;

/// What is kept of an answer.
#[derive(Clone)]
struct Priced {
    cost: Cost,
    /// `Planned::block`.
    block: Option<Block>,
}

pub struct Prices<'a> {
    pub backend: &'a dyn Backend,
    /// Of the program (`ir::interpret::Dtypes`).
    pub dtypes: &'a Dtypes,
    pub rule: Rule,
    /// How many bytes of DRAM traffic a cycle is worth (5.1).
    pub bytes_a_cycle: f64,
    /// How many kernels are planned at once.
    pub(super) threads: usize,
    /// By name of a quantize, the share of outliers that is expected.
    outlier_rates: &'a HashMap<String, f64>,
    /// The answers so far, by the text of the kernel: layers repeat.
    kept: Mutex<HashMap<String, Result<Priced, Refusal>>>,
    /// The same by what the text is made of, as fusion asks for a kernel many times.
    seen: Mutex<HashMap<Seen, Result<Priced, Refusal>>>,
    /// The ops of all kernels that were planned: the time of a plan follows them.
    planned_ops: AtomicUsize,
}

/// A kernel that can run: how it is made of its ops, and its plan.
pub struct Made {
    pub planned: Planned,
    /// As `Trial` has them.
    pub made_for: HashMap<String, String>,
    pub stack: Option<Stack>,
}

/// All that the text of a kernel follows from: its ops, those of their values that it
/// gives, which of its weights can be stored in another form, and its options.
#[derive(PartialEq, Eq, Hash)]
struct Seen {
    group: Arc<Group>,
    gives: Vec<ValueId>,
    weights: Vec<(ValueId, bool)>,
    options: String,
}

/// A kernel whose price is asked for.
enum Asked {
    Known(Result<Priced, Refusal>),
    Open(Box<Open>),
}

/// One whose price is not known yet.
struct Open {
    seen: Seen,
    trial: Trial,
    options: PlanOptions,
    text: String,
}

/// What tells a kernel from others: two with the same text get the same plan.
pub fn text(trial: &Trial, options: &PlanOptions) -> String {
    format!("{}{options:?}", trial.text())
}

/// One way to go on.
#[derive(Clone)]
pub struct Change<'a> {
    /// All kernels after it.
    pub groups: Groups<'a>,
    /// The kernels that it takes away, and those it puts in their place.
    pub gone: Vec<KernelId>,
    pub new: Vec<KernelId>,
}

impl<'a> Change<'a> {
    pub fn new(groups: &Groups<'a>, gone: &[KernelId], put: Vec<Group>) -> Self {
        let (groups, new) = groups.with(gone, put);
        Self {
            groups,
            gone: gone.to_vec(),
            new,
        }
    }
    /// Leaves everything as it is.
    pub fn none(groups: &Groups<'a>) -> Self {
        Self::new(groups, &[], vec![])
    }
}

impl<'a> Prices<'a> {
    pub fn new(
        backend: &'a dyn Backend,
        dtypes: &'a Dtypes,
        rule: Rule,
        bytes_a_cycle: f64,
        threads: usize,
        outlier_rates: &'a HashMap<String, f64>,
    ) -> Self {
        Self {
            backend,
            dtypes,
            rule,
            bytes_a_cycle,
            threads,
            outlier_rates,
            kept: Mutex::new(HashMap::new()),
            seen: Mutex::new(HashMap::new()),
            planned_ops: AtomicUsize::new(0),
        }
    }

    /// The same with the price of a cycle in this program: one per cent of its cycles is worth
    /// `latency_weight` per cent of its traffic (5.1), both with nothing fused, each op of
    /// `single` a kernel and each move a copy of the CPU.
    pub fn of_program(self, single: &Groups, latency_weight: f64) -> Self {
        let kernels = single.kernels().into_iter();
        let asked: Vec<_> = kernels.map(|kernel| (single, kernel)).collect();
        let kernels = self.of_all(&asked).into_iter().flatten();
        let moves = single.ops().iter().filter(|&&op| single.is_move(op));
        let total: Cost = kernels.chain(moves.map(|&op| self.copy(single, op))).sum();
        let bytes_a_cycle = total.dram_bytes as f64 / total.cycles.max(1) as f64;
        Self {
            bytes_a_cycle: latency_weight * bytes_a_cycle,
            ..self
        }
    }

    /// The price of one of the kernels as it stands among the others.
    pub fn of(&self, groups: &Groups, kernel: KernelId) -> Answer {
        let mut answers = self.of_all(&[(groups, kernel)]);
        answers.pop().expect("one was asked")
    }

    /// The prices of kernels; those not known yet are planned in parallel.
    pub fn of_all(&self, asked: &[(&Groups, KernelId)]) -> Vec<Answer> {
        let priced = self.priced(asked).into_iter();
        priced.map(|priced| Ok(priced?.cost)).collect()
    }

    fn priced(&self, asked: &[(&Groups, KernelId)]) -> Vec<Result<Priced, Refusal>> {
        let asked = asked.iter().map(|&(groups, kernel)| {
            check(groups, kernel)?;
            self.asked(groups, kernel, self.options(groups, kernel))
        });
        self.answers(asked.collect())
    }

    fn asked(
        &self,
        groups: &Groups,
        kernel: KernelId,
        options: PlanOptions,
    ) -> Result<Asked, Refusal> {
        let seen = Seen {
            group: groups.shared_group(kernel),
            gives: groups.gives(kernel),
            weights: groups.weights(kernel),
            options: format!("{options:?}"),
        };
        if let Some(priced) = self.seen.lock().expect("no plan panics").get(&seen) {
            return Ok(Asked::Known(priced.clone()));
        }
        let (trial, _) = extract(groups, kernel, self.dtypes, self.backend)?;
        Ok(Asked::Open(Box::new(Open {
            text: text(&trial, &options),
            seen,
            trial,
            options,
        })))
    }

    fn answers(&self, asked: Vec<Result<Asked, Refusal>>) -> Vec<Result<Priced, Refusal>> {
        let mut open: Vec<&Open> = vec![];
        {
            let kept = self.kept.lock().expect("no plan panics");
            for one in asked.iter().flatten() {
                let Asked::Open(one) = one else { continue };
                let is_known =
                    kept.contains_key(&one.text) || open.iter().any(|other| other.text == one.text);
                if !is_known {
                    open.push(one);
                }
            }
        }
        self.plan_all(&open);
        let kept = self.kept.lock().expect("no plan panics");
        let mut seen = self.seen.lock().expect("no plan panics");
        let mut priced = |one| match one {
            Asked::Known(priced) => priced,
            Asked::Open(one) => {
                let priced = kept[&one.text].clone();
                seen.insert(one.seen, priced.clone());
                priced
            }
        };
        asked.into_iter().map(|one| priced(one?)).collect()
    }

    /// How much was planned so far, in ops.
    pub fn planned_ops(&self) -> usize {
        self.planned_ops.load(Ordering::Relaxed)
    }

    /// What the plan of a kernel has to keep to: the first matrix op that reads an outlier
    /// matrix cuts it, the quantize packs that tile in one block or several, and all
    /// that read it get the blocks that are packed (3.3).
    pub fn options(&self, groups: &Groups, kernel: KernelId) -> PlanOptions {
        let run = |value| groups.longest_run(value);
        let options = |kernel, outliers| {
            let [result_tables, input_tables] = tables_of(groups, kernel);
            // Blocks of rows that a kernel picks itself lie where the rows do.
            let input_run = |(value, table): (ValueId, &Option<Rows>)| {
                let rows = table.as_ref().and_then(|_| groups.program.rows_of(value));
                groups.input_run(rows.unwrap_or(value))
            };
            let reads = groups.reads(kernel).into_iter().zip(&input_tables);
            let input_runs = reads.map(input_run).collect();
            PlanOptions {
                bytes_a_cycle: self.bytes_a_cycle,
                tile: groups.tile_of(kernel).cloned(),
                outliers,
                longest_runs: groups.gives(kernel).into_iter().map(run).collect(),
                input_runs,
                result_tables,
                input_tables,
            }
        };
        let Some(packs) = groups.outliers(kernel) else {
            return options(kernel, None);
        };
        let rate = self.outlier_rate(groups.program, packs);
        let outliers = |block| Some(Outliers { rate, block });
        let block_of = |kernel, given| {
            let asked = self.asked(groups, kernel, options(kernel, outliers(given)));
            self.answers(vec![asked]).pop()?.ok()?.block
        };
        let first = groups.first_reader(packs);
        let cut = first.and_then(|first| block_of(first, None));
        let block = match groups.holders(packs).first() {
            Some(&packer) if packer != kernel => block_of(packer, cut),
            _ => cut,
        };
        options(kernel, outliers(block))
    }

    /// The share of outliers that is expected of a quantize; without a record of it, the
    /// largest that it has room for.
    fn outlier_rate(&self, program: &Module, packs: OpId) -> f64 {
        let known = self.outlier_rates.get(&program[packs].name).copied();
        known.unwrap_or_else(|| program[packs].arg("max_pct").unwrap_or(1.))
    }

    fn plan_all(&self, open: &[&Open]) {
        let next = AtomicUsize::new(0);
        let work = || {
            while let Some(one) = open.get(next.fetch_add(1, Ordering::Relaxed)) {
                let made = self.make(&one.trial, &one.options);
                let priced = made.map(|made| Priced {
                    cost: made.planned.cost,
                    block: made.planned.block(),
                });
                let mut kept = self.kept.lock().expect("no plan panics");
                // Two that asked at once count as one, so that it is the same in each run.
                if kept.insert(one.text.clone(), priced).is_none() {
                    let ops = &one.trial.module[one.trial.kernel()].regions;
                    let ops = one.trial.module[ops[0]].operations.len();
                    self.planned_ops.fetch_add(ops, Ordering::Relaxed);
                }
            }
        };
        thread::scope(|scope| {
            for _ in 1..self.threads.min(open.len()) {
                scope.spawn(work);
            }
            work();
        });
    }

    /// The best way to make a kernel of some ops. If none runs, why the first does not.
    ///
    pub fn make(&self, trial: &Trial, options: &PlanOptions) -> Result<Made, Refusal> {
        let mut trial = trial.clone();
        trial.name_values();
        let ways = self.ways(&trial)?.into_iter();
        let mut ways: Vec<Result<Made, Refusal>> = ways
            .map(|way| self.make_one(way, &trial.known, options))
            .collect();
        let cost = |way: &Result<Made, Refusal>| way.as_ref().ok().map(|made| made.planned.cost);
        let costs: Vec<Option<Cost>> = ways.iter().map(cost).collect();
        let best = match self.rule {
            Rule::Price => choose(&costs, self.bytes_a_cycle),
            Rule::First => costs.iter().position(Option::is_some),
        };
        ways.swap_remove(best.unwrap_or(0))
    }

    /// The ways to make a kernel of some ops: linears on one input are one linear (2.4),
    /// and one that is read in equal parts can store its weight for that (2.6). A
    /// pointwise op is computed once, or again for each slice of it that is read (2.9).
    fn ways(&self, trial: &Trial) -> Result<Vec<Trial>, Refusal> {
        let stacked = stack(trial, self.backend.block())?;
        let mut made: Vec<Trial> = stacked.into_iter().collect();
        let body = &trial.module[trial.module[trial.kernel()].regions[0]].operations;
        let is_matrix_op = |op: &&OpId| trial.module[**op].target.is_matrix();
        if made.is_empty() || body.iter().filter(is_matrix_op).count() == 1 {
            made.push(trial.clone());
        }
        let mut ways = vec![];
        for trial in made {
            let shared = self.backend.may_share(&trial.module, trial.kernel());
            shared.map_err(|why| Refusal::new(Check::Membership, why.reason))?;
            let (mut once, mut again) = (trial.clone(), trial);
            lift(&mut once, false)?;
            lift(&mut again, true)?;
            let differ = once.text() != again.text();
            ways.push(once);
            ways.extend(differ.then_some(again));
        }
        Ok(ways)
    }

    fn make_one(
        &self,
        way: Trial,
        known: &BTreeMap<String, Contents>,
        options: &PlanOptions,
    ) -> Result<Made, Refusal> {
        let mut options = options.clone();
        if let Some(stack) = &way.stack {
            let runs = |nth: &Option<usize>| options.longest_runs.get((*nth)?).copied()?;
            options.longest_runs = stack.results.iter().map(runs).collect();
            let table = |nth: &Option<usize>| options.result_tables.get((*nth)?).cloned()?;
            options.result_tables = stack.results.iter().map(table).collect();
        }
        let mut shaped = shape(&way, self.backend)?;
        shaped.read_known(known)?;
        let planned = self
            .backend
            .plan(&shaped.module, &shaped.dtypes, &options)?;
        let mut made_for = shaped.made_for;
        for (new, old) in &planned.made_for {
            if let Some(first) = made_for.get(old).cloned() {
                made_for.insert(new.clone(), first);
            }
        }
        Ok(Made {
            planned,
            made_for,
            stack: shaped.stack,
        })
    }

    /// Plans the kernels that some changes make, all in parallel, so that their prices
    /// are known.
    pub fn prepare(&self, changes: &[Change]) {
        let asked = changes
            .iter()
            .flat_map(|change| change.new.iter().map(|&kernel| (&change.groups, kernel)));
        self.of_all(&asked.collect::<Vec<_>>());
    }

    /// The best of some changes of the same groups, by its place. None if none of them can
    /// run. The last one leaves the groups as they are.
    ///
    /// * `waiting`: kernels that may still take a move of the CPU, so that a copy which
    ///   only they read costs nothing (5.2).
    pub fn best(&self, changes: &[Change], waiting: &BTreeSet<KernelId>) -> Option<usize> {
        let costs = self.costs(changes, waiting);
        match self.rule {
            Rule::Price => choose(&costs, self.bytes_a_cycle),
            Rule::First => {
                let most = costs.last().copied().flatten();
                let runs = |cost: Cost| most.is_none_or(|most| cost.dram_bytes <= most.dram_bytes);
                costs.iter().position(|cost| cost.is_some_and(runs))
            }
        }
    }

    /// Why a change is not made of these groups: what refuses a kernel of it, or its cost
    /// against that of the kernels it takes away.
    pub fn why_not(&self, groups: &Groups, change: &Change) -> Refusal {
        let new = change
            .new
            .iter()
            .map(|&kernel| self.of(&change.groups, kernel));
        if let Some(Err(why)) = new.into_iter().find(Result::is_err) {
            return why;
        }
        let two = [Change::none(groups), change.clone()];
        let costs = self.costs(&two, &BTreeSet::new());
        let (Some(apart), Some(one)) = (costs[0], costs[1]) else {
            return Refusal::new(Check::Cost, "its kernels have no plan apart");
        };
        let more = |one: i64, apart: i64| 100. * (one - apart) as f64 / apart.max(1) as f64;
        let time = more(one.cycles, apart.cycles);
        let dram = more(one.dram_bytes, apart.dram_bytes);
        let check = match self.rule {
            Rule::Price => Check::Cost,
            Rule::First => Check::Dram,
        };
        Refusal::new(
            check,
            format!("priced {time:+.1} % cycles, {dram:+.1} % DRAM against its kernels apart"),
        )
    }

    /// The kernels that some of the changes take away, and those that pack or read the same
    /// outliers as one of these: their blocks change with it (3.3). Also those that stay but
    /// store something else, as a move that they share with a kernel which no longer does it,
    /// or store it elsewhere, as a piece of a cat that a kernel takes over from the CPU.
    fn touched(changes: &[Change]) -> BTreeSet<KernelId> {
        let gone = changes.iter().flat_map(|change| &change.gone);
        let mut touched: BTreeSet<KernelId> = gone.copied().collect();
        for change in changes {
            let left = touched.iter().filter(|&&kernel| change.groups.has(kernel));
            let packs = left.filter_map(|&kernel| change.groups.outliers(kernel));
            let packs: BTreeSet<OpId> = packs.collect();
            let sharing = packs.iter().flat_map(|&op| change.groups.with_outliers(op));
            touched.extend(sharing.filter(|kernel| !change.new.contains(kernel)));
        }
        let mut makers: BTreeSet<KernelId> = BTreeSet::new();
        for Change { groups, new, .. } in changes {
            let readers = touched.iter().chain(new).filter(|&&one| groups.has(one));
            let mut open: Vec<_> = readers.flat_map(|&kernel| groups.reads(kernel)).collect();
            while let Some(op) = open.pop().map(|value| groups.maker(value)) {
                let Some(op) = op else { continue };
                match groups.makes(op) {
                    Some(maker) => drop(makers.insert(maker)),
                    None if groups.is_move(op) => {
                        open.extend(groups.program[op].all_input_values());
                    }
                    None => {}
                }
            }
        }
        let stores_alike = |&kernel: &KernelId| {
            let having = changes.iter().map(|change| &change.groups);
            let mut stored = having.filter(|groups| groups.has(kernel)).map(|groups| {
                let gives = groups.gives(kernel).into_iter();
                gives
                    .map(|value| (value, groups.longest_run(value)))
                    .collect::<Vec<_>>()
            });
            let first = stored.next();
            stored.all(|stored| Some(stored) == first)
        };
        let is_new = |kernel: &KernelId| changes.iter().any(|change| change.new.contains(kernel));
        let others = makers
            .into_iter()
            .filter(|one| !is_new(one) && !stores_alike(one));
        touched.extend(others);
        touched
    }

    /// The DRAM traffic that a change saves. Both sides can run.
    pub fn saved_dram(&self, groups: &Groups, change: &Change) -> i64 {
        let two = [Change::none(groups), change.clone()];
        let costs = self.costs(&two, &BTreeSet::new());
        let dram = |cost: Option<Cost>| cost.map_or(0, |cost| cost.dram_bytes);
        dram(costs[0]) - dram(costs[1])
    }

    /// What each change costs in the kernels and copies in which they differ; None for
    /// one that cannot run.
    fn costs(&self, changes: &[Change], waiting: &BTreeSet<KernelId>) -> Vec<Option<Cost>> {
        let touched = Self::touched(changes);
        let kernels = |change: &Change| {
            let left = touched.iter().copied();
            let left = left.filter(|&kernel| change.groups.has(kernel));
            change.new.iter().copied().chain(left).collect()
        };
        let kernels: Vec<Vec<KernelId>> = changes.iter().map(kernels).collect();
        let copies = self.copies(changes, &kernels, waiting);
        let asked = changes.iter().zip(&kernels);
        let asked = asked
            .flat_map(|(change, kernels)| kernels.iter().map(|&kernel| (&change.groups, kernel)));
        let mut answers = self.of_all(&asked.collect::<Vec<_>>()).into_iter();
        let mut costs = vec![];
        for ((change, kernels), copies) in changes.iter().zip(&kernels).zip(&copies) {
            let planned = answers.by_ref().take(kernels.len()).map(Answer::ok);
            // All at once: a sum would leave the answers behind the first None.
            let planned: Vec<Option<Cost>> = planned.collect();
            let copied = copies.iter().map(|&op| Some(self.copy(&change.groups, op)));
            costs.push(planned.into_iter().chain(copied).sum());
        }
        costs
    }

    /// By change, the moves that the CPU then does, but not those it does in all.
    ///
    /// * `kernels`: by change, those that are compared.
    fn copies(
        &self,
        changes: &[Change],
        kernels: &[Vec<KernelId>],
        waiting: &BTreeSet<KernelId>,
    ) -> Vec<BTreeSet<OpId>> {
        let moves: BTreeSet<OpId> = changes
            .iter()
            .zip(kernels)
            .flat_map(|(change, kernels)| {
                let held = kernels
                    .iter()
                    .flat_map(|&kernel| change.groups.group(kernel));
                held.filter(|&&op| change.groups.is_move(op))
            })
            .copied()
            .collect();
        let mut copied: Vec<BTreeSet<OpId>> = changes
            .iter()
            .map(|change| {
                let copied = moves.iter().copied();
                copied
                    .filter(|&op| change.groups.is_hosted(op) && !change.groups.waits(op, waiting))
                    .collect()
            })
            .collect();
        let anyway = copied
            .iter()
            .cloned()
            .reduce(|some, others| &some & &others)
            .unwrap_or_default();
        copied.iter_mut().for_each(|own| *own = &*own - &anyway);
        copied
    }

    /// What the CPU takes for a move. A piece of a cat that a kernel computes is stored
    /// into its place.
    pub fn copy(&self, groups: &Groups, op: OpId) -> Cost {
        let mut pieces = vec![];
        if groups.program[op].target == ops::CAT {
            pieces = groups.program[op].all_input_values();
            pieces.retain(|&piece| {
                let maker = groups.maker(piece);
                maker.is_some_and(|maker| !groups.is_hosted(maker))
            });
        }
        self.backend.host_cost(groups.program, op, &pieces)
    }
}

impl Add for Cost {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            cycles: self.cycles + other.cycles,
            dram_bytes: self.dram_bytes + other.dram_bytes,
        }
    }
}
impl Sum for Cost {
    fn sum<I: Iterator<Item = Self>>(costs: I) -> Self {
        costs.fold(Self::default(), Self::add)
    }
}

/// By result and by input of a kernel, the table of where its blocks of rows start.
fn tables_of(groups: &Groups, kernel: KernelId) -> [Vec<Option<Rows>>; 2] {
    let program = groups.program;
    let mut known = vec![];
    let mut rows = |dims: usize, first: ValueId| {
        let table = known.iter().position(|&other| other == first);
        let table = table.unwrap_or_else(|| {
            known.push(first);
            known.len() - 1
        });
        Rows {
            table,
            dims,
            typ: program[first].typ.clone(),
        }
    };
    let given = groups.gives(kernel).into_iter().map(|value| {
        let (_, first) = program.rows_given(value)?;
        Some(rows(2, first))
    });
    let given = given.collect();
    let read = groups.reads(kernel).into_iter().map(|value| {
        let (dims, first) = program.table_of_blocks(value)?;
        is_only_loaded(groups, program.first_form(value)).then(|| rows(dims, first))
    });
    let read = read.collect();
    [given, read]
}

/// Whether kernels load blocks of rows where the rows lie, so that no one needs them in a buffer
/// of their own. The table has them taken one by one, as suits matrices and one row alone; of
/// several rows a kernel takes many at once, and one number the CPU hands to it.
fn is_only_loaded(groups: &Groups, blocks: ValueId) -> bool {
    let program = groups.program;
    let shape = program.shape(blocks);
    let suits = match program.table_of_blocks(blocks) {
        Some((0, _)) => shape.iter().product::<i64>() > 1,
        Some(_) => shape.len() > 2,
        None => false,
    };
    let mut users = program[blocks].users.iter();
    suits
        && users.all(|&user| match groups.is_view(user) {
            true => is_only_loaded(groups, program[user].results[0]),
            false => !groups.is_hosted(user),
        })
}
