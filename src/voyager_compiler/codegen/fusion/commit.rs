//! Writes the kernels into the program (section 3).
//!
//! The program is written anew, region by region, and each step stands behind what it
//! waits for: a kernel where its last computed op stood, its readers behind it (3.1). A kernel is
//! the module it was planned in, put in the place of its ops. What stands beside the
//! kernel there, views and slices of what it stores, stands beside it here (3.2), and
//! weights that are joined ahead of it become a parameter (3.6).
use super::extract::{create_function, create_ours, extract, kernel_of, Trial};
use super::groups::{Groups, KernelId, Step, WEIGHTS};
use super::history::History;
use super::names::{kernel_name, main_op, own_name, stacked_name};
use super::placed::placed;
use super::price::{text, Made, Prices};
use super::replay::Replay;
use super::report::{Decision, HostCopies, KernelEntry};
use super::writes::read_by;
use super::Refusal;
use crate::codegen::backend::PlanOptions;
use crate::codegen::bufferize::{Kernel, Pieces};
use crate::codegen::ir::interpret::{reads_from_outside, Dtypes};
use crate::codegen::ir::module::{fail, Arg, IdMap, Module, OpId, RegionId, Result, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views::Move;
use indexmap::{IndexMap, IndexSet};
use pyo3::prelude::*;
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet};
use std::sync::Arc;

/// A program with its kernels.
pub struct Fused {
    pub module: Module,
    pub dtypes: Dtypes,
    /// In the order they stand in, those of a branch where its `cond` stands.
    pub kernels: Vec<FusedKernel>,
    pub parameters: Vec<Derived>,
    pub report: Vec<KernelEntry>,
    pub copies: HostCopies,
    pub decisions: Vec<Decision>,
    pub replay: Option<Replay>,
    /// By name of a value here that stands for one of the program, the name of that. Two
    /// can stand for the same one, which two kernels compute.
    pub origins: HashMap<String, String>,
    /// The pieces that lie in the cat they belong to (`Groups::cat_of`).
    pub pieces: Pieces,
    pub warnings: Vec<String>,
}

pub struct FusedKernel {
    /// Its op in the module, and the name of that.
    pub op: OpId,
    pub name: String,
    /// Its plan, for this module.
    pub nest: Kernel,
    pub made: Arc<Made>,
    /// The op it is called after.
    pub main: Target,
    /// What the program calls its ops but the moves, first to last.
    pub ops: Vec<String>,
    /// All it holds, as the program before fusion calls them.
    pub group: Vec<String>,
    /// By name of one in the module it was planned in, what the program calls an op, and
    /// what this module calls a value from outside.
    pub names: HashMap<String, String>,
    /// By name of a value of the extracted kernel, the one of the program (`Made`).
    pub stood: HashMap<String, ValueId>,
    /// Where fusion has it.
    pub region: RegionId,
    pub kernel: KernelId,
}

/// A parameter that is made of others, as the joined weights of a stack.
#[derive(Clone)]
pub struct Derived {
    pub path: String,
    /// Its function takes nothing and gives the parameter.
    pub module: Module,
    pub dtypes: Dtypes,
}

/// What a kernel shares with the program around it, for running it alone.
#[pyclass(frozen, get_all)]
pub struct Boundary {
    pub kernel: String,
    /// Not its parameters.
    pub reads: Vec<Shared>,
    pub gives: Vec<Shared>,
}

/// A value of the program before fusion that a kernel reads or gives.
#[pyclass(frozen, get_all, skip_from_py_object)]
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Shared {
    /// Its name there.
    pub value: String,
    /// The name of a place that has it in the compiled program, and the shape that it is
    /// seen in there.
    pub place: String,
    pub shape: Vec<i64>,
    /// Its name beside the kernels, and its shape there.
    pub fused: String,
    pub fused_shape: Vec<i64>,
    /// Whether the model stores it.
    pub is_parameter: bool,
    /// Of what a kernel gives, which of its results it is, and where that comes from if a
    /// block quantize made it.
    pub result: usize,
    pub quantized: Option<Quantized>,
}

/// A result of a block quantize in a kernel, which only views and permutes follow.
#[pyclass(frozen, get_all, skip_from_py_object)]
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Quantized {
    /// The name of the quantize, and which of its results it is.
    pub op: String,
    pub result: usize,
    pub block_size: i64,
    /// The shape that the quantize gives it in.
    pub shape: Vec<i64>,
    /// First to last, the shape of each view, or the order of each permute.
    pub moves: Vec<(Option<Vec<i64>>, Option<Vec<usize>>)>,
}

/// The boundary of each kernel of a fused program, through what stands beside it.
///
/// * `origins`: as `Fused` has them.
/// * `places`: by name of a value of the program, that of its place in the compiled one.
///
/// * `blocks`: as `Metadata` has them.
///
/// What a kernel gives in an order that no value of the program has goes by its own name.
pub fn boundaries(
    module: &Module,
    origins: &HashMap<String, String>,
    places: &HashMap<String, String>,
    blocks: &HashSet<String>,
) -> Vec<Boundary> {
    let place_of = |value: ValueId| {
        let place = places.get(&module[value].name)?;
        Some((place.clone(), module.shape(value).to_vec()))
    };
    let origin_of = |value: ValueId| origins.get(&module[value].name).cloned();
    let shared = |value: ValueId, origin: String, (place, shape): (String, Vec<i64>)| Shared {
        value: origin,
        place,
        shape,
        fused: module[value].name.clone(),
        fused_shape: module.shape(value).to_vec(),
        is_parameter: module
            .maker(value)
            .is_some_and(|op| module[op].target == ops::GET_ATTR),
        result: 0,
        quantized: None,
    };
    let is_view = |op: OpId| matches!(module.move_of(&module[op]), Ok(Some(Move::View)));
    // Blocks without a place of their own lie in the rows they give: these, and the table of
    // where each starts.
    let rows_given = |value: ValueId| {
        let given = module.rows_given(value)?;
        blocks.contains(&module[value].name).then_some(given)
    };
    let boundary = |op: OpId| {
        // A value can be told and its place be that of a view of it, or the other way
        // round. What is behind an op that moves elements has a place of its own.
        let mut reads = BTreeSet::new();
        let read = reads_from_outside(module, module[op].regions[0]).into_iter();
        let results = module[op].results.iter();
        let tables = results.filter_map(|&result| Some(rows_given(result)?.1));
        let mut open: Vec<_> = read.chain(tables).map(|value| (value, None)).collect();
        while let Some((value, place)) = open.pop() {
            let place = place.or_else(|| place_of(value));
            if let (Some(origin), Some(place)) = (origin_of(value), place.clone()) {
                reads.insert(shared(value, origin, place));
                continue;
            }
            let Some(maker) = module.maker(value) else {
                continue;
            };
            if !is_move(module, maker) {
                if let (ops::KERNEL, Some(place)) = (module[maker].target, place) {
                    reads.insert(shared(value, module[value].name.clone(), place));
                } else if blocks.contains(&module[value].name) {
                    // The kernel reads these blocks where the rows lie, by the table.
                    let operands = module[maker].all_input_values().into_iter();
                    open.extend(operands.map(|value| (value, None)));
                }
                continue;
            }
            let place = place.filter(|_| is_view(maker));
            let operands = module[maker].all_input_values().into_iter();
            open.extend(operands.map(|value| (value, place.clone())));
        }
        let mut gives = vec![];
        for (nth, &result) in module[op].results.iter().enumerate() {
            let quantized = quantized(module, op, nth);
            let mut give = |value, origin, place| {
                gives.push(Shared {
                    result: nth,
                    quantized: quantized.clone(),
                    ..shared(value, origin, place)
                });
            };
            let mut is_told = false;
            let result = rows_given(result).map_or(result, |(rows, _)| rows);
            let mut open = vec![(result, None, None)];
            while let Some((value, origin, place)) = open.pop() {
                let (own_origin, own_place) = (origin_of(value), place_of(value));
                let is_new = own_origin.is_some() || own_place.is_some();
                let (origin, place) = (own_origin.or(origin), own_place.or(place));
                if let (true, Some(origin), Some(place)) = (is_new, &origin, &place) {
                    give(value, origin.clone(), place.clone());
                    is_told = true;
                }
                // A clone holds the same values, but in a buffer that the CPU writes.
                let names = |op: OpId| is_view(op) && module[op].target != ops::CLONE;
                let views = module[value].users.iter().filter(|&&op| names(op));
                let views = views.flat_map(|&op| &module[op].results);
                open.extend(views.map(|&view| (view, origin.clone(), place.clone())));
            }
            if let (false, Some(place)) = (is_told, place_of(result)) {
                give(result, module[result].name.clone(), place);
            }
        }
        Boundary {
            kernel: module[op].name.clone(),
            reads: reads.into_iter().collect(),
            gives,
        }
    };
    let ops = module.walk(module.body).into_iter();
    let kernels = ops.filter(|&op| module[op].target == ops::KERNEL);
    kernels.map(boundary).collect()
}

/// Which result of a block quantize the `nth` one of a kernel is, if only views and
/// permutes stand between. A cat whose pieces are quantized one by one counts as one
/// quantize, also with the same permutes ahead of each piece.
fn quantized(module: &Module, kernel: OpId, nth: usize) -> Option<Quantized> {
    let last = *module[module[kernel].regions[0]].operations.last()?;
    let given: Vec<&Arg> = module[last].arg("values").ok()?;
    let Arg::Value(value) = *given.get(nth)? else {
        return None;
    };
    // The quantize that gives a value, and which of its results it is.
    let given_by = |value: ValueId| {
        let op = &module[module.maker(value)?];
        let is_quantize = [ops::QUANTIZE_MX, ops::QUANTIZE_MX_OUTLIER].contains(&op.target);
        let result = op.results.iter().position(|&result| result == value)?;
        is_quantize.then_some((op, result))
    };
    // The value, or behind a cat its pieces and the dim that they are joined along.
    let (mut pieces, mut joined, mut moves) = (vec![*value], None, vec![]);
    loop {
        if let Some((quantize, result)) = given_by(pieces[0]) {
            let is_alike = |&piece: &ValueId| given_by(piece).is_some_and(|(_, nth)| nth == result);
            if !pieces.iter().all(is_alike) {
                return None;
            }
            let mut shape = module.shape(pieces[0]).to_vec();
            if let Some(dim) = joined {
                shape[dim] = pieces.iter().map(|&piece| module.shape(piece)[dim]).sum();
            }
            moves.reverse();
            return Some(Quantized {
                op: quantize.name.clone(),
                result,
                block_size: quantize.arg("block_size").ok()?,
                shape,
                moves,
            });
        }
        let makers: Option<Vec<OpId>> = pieces.iter().map(|&piece| module.maker(piece)).collect();
        let makers = makers?;
        let op = &module[makers[0]];
        if op.target == ops::CAT && joined.is_none() {
            joined = Some(op.arg::<i64>("dim").ok()? as usize);
            pieces = op.all_input_values();
            continue;
        }
        let what = module.move_of(op).ok()??;
        let is_same =
            |&maker: &OpId| module.move_of(&module[maker]).ok().flatten().as_ref() == Some(&what);
        if !makers.iter().all(is_same) {
            return None;
        }
        moves.push(match what {
            Move::View if joined.is_none() => (Some(module.shape(pieces[0]).to_vec()), None),
            Move::Permute(order) => {
                joined = joined.map(|dim| order[dim]);
                (None, Some(order))
            }
            _ => return None,
        });
        let sources = makers
            .iter()
            .map(|&maker| module[maker].all_input_values().first().copied());
        pieces = sources.collect::<Option<Vec<ValueId>>>()?;
    }
}

type Written<T = ()> = std::result::Result<T, Refusal>;

/// Writes `program` with the kernels that `regions` have.
///
/// * `is_told`: as `names::kernel_name` takes it.
/// * `stored`: the paths of the parameters that earlier programs store.
pub fn commit(
    program: &Module,
    regions: &HashMap<RegionId, (Groups, History)>,
    prices: &Prices,
    is_told: &dyn Fn(OpId) -> bool,
    stored: &HashSet<String>,
) -> Written<Fused> {
    let mut module = Module::default();
    for op in program.walk(program.body) {
        module.reserve_name(&program[op].name);
    }
    let body = module.body;
    let mut writer = Writer {
        program,
        regions,
        prices,
        is_told,
        stored,
        stands: HashMap::new(),
        made: HashMap::new(),
        joined: HashMap::new(),
        function: body,
        fused: Fused {
            module,
            dtypes: Dtypes::new(),
            kernels: vec![],
            parameters: vec![],
            report: vec![],
            copies: HostCopies::default(),
            decisions: vec![],
            replay: None,
            origins: HashMap::new(),
            pieces: Pieces::new(),
            warnings: vec![],
        },
    };
    writer.write_region(program.body, body)?;
    Ok(writer.fused)
}

struct Writer<'a> {
    program: &'a Module,
    regions: &'a HashMap<RegionId, (Groups<'a>, History)>,
    prices: &'a Prices<'a>,
    is_told: &'a dyn Fn(OpId) -> bool,
    stored: &'a HashSet<String>,
    /// By value of the program, the one in the new module.
    stands: HashMap<ValueId, ValueId>,
    /// By the text of an extracted kernel, how it is made: layers repeat.
    made: HashMap<String, Arc<Made>>,
    /// By the text of what makes a joined parameter, its value: several can read it.
    joined: HashMap<String, ValueId>,
    /// The body of the new function.
    function: RegionId,
    fused: Fused,
}

/// The program around the kernels.
impl Writer<'_> {
    /// Writes the ops of a region at the end of `to`.
    fn write_region(&mut self, region: RegionId, to: RegionId) -> Written {
        let outer = self.fused.module.inserting_at_end(to);
        let steps = match self.regions.get(&region) {
            Some((groups, _)) => in_order(groups)?,
            None => {
                let ops = self.program[region].operations.iter();
                ops.map(|&op| Step::Host(op)).collect()
            }
        };
        for step in steps {
            match step {
                Step::Host(op) => self.write_op(op)?,
                Step::Kernel(kernel) => self.write_kernel(region, kernel)?,
            }
        }
        self.fused.module.inserting_at(outer);
        Ok(())
    }

    /// Writes an op of the CPU, or one that holds others.
    fn write_op(&mut self, op: OpId) -> Written {
        let operation = &self.program[op];
        if operation.target == ops::GET_ATTR {
            // It stands ahead of the first op that reads it, if any still does.
            return Ok(());
        }
        // Also what its regions read from around it: one of them would keep it for itself.
        for value in read_by(self.program, op) {
            let maker = self.program.maker(value);
            if maker.is_some_and(|maker| self.program[maker].parent == operation.parent) {
                self.value(value)?;
            }
        }
        let mut regions = vec![];
        for &region in &operation.regions {
            let arguments = &self.program[region].arguments;
            let named = arguments.iter().map(|&argument| {
                let argument = &self.program[argument];
                (&*argument.name, argument.typ.clone())
            });
            let new = self.fused.module.create_region(named.collect());
            if operation.target == ops::FUNC {
                self.function = new;
            }
            let given = self.fused.module[new].arguments.clone();
            for (&old, new) in arguments.iter().zip(given) {
                self.stand_for(old, new);
            }
            self.write_region(region, new)?;
            regions.push(new);
        }
        self.copy(op, regions)?;
        Ok(())
    }

    /// The new value for one of the program. A view or a parameter is written now.
    fn value(&mut self, old: ValueId) -> Result<ValueId> {
        if !self.stands.contains_key(&old) {
            let reads = |op: &OpId| {
                let operation = &self.program[*op];
                let what = self.program.move_of(operation);
                operation.target == ops::GET_ATTR || matches!(what, Ok(Some(Move::View)))
            };
            let Some(op) = self.program.maker(old).filter(reads) else {
                let name = &self.program[old].name;
                return fail(format!("{name} is read before it is made"));
            };
            for value in self.program[op].all_input_values() {
                self.value(value)?;
            }
            self.copy(op, vec![])?;
        }
        Ok(self.stands[&old])
    }

    fn copy(&mut self, op: OpId, regions: Vec<RegionId>) -> Result<()> {
        let (program, to) = (self.program, &mut self.fused.module);
        let name = &program[op].name;
        to.claim_name(name);
        let made = copy_op(program, op, to, &self.stands, regions, name)?;
        for (&old, new) in program[op].results.iter().zip(made) {
            self.stand_for(old, new);
        }
        self.note_pieces(op)
    }

    /// Notes which pieces of a cat lie in it, if `op` is one.
    fn note_pieces(&mut self, op: OpId) -> Result<()> {
        let cat = &self.program[op];
        if cat.target != ops::CAT {
            return Ok(());
        }
        let (groups, _) = &self.regions[&cat.parent];
        let new = self.fused.module.maker(self.stands[&cat.results[0]]);
        let new = new.expect("an op makes its result");
        let pieces: Vec<ValueId> = cat.arg("tensors")?;
        for (nth, piece) in pieces.into_iter().enumerate() {
            if groups.cat_of(groups.ahead_of_views(piece)) == Some((op, nth)) {
                self.fused.pieces.insert((new, nth));
            }
        }
        Ok(())
    }

    fn stand_for(&mut self, old: ValueId, new: ValueId) {
        self.stands.insert(old, new);
        let (name, here) = (&self.program[old].name, &self.fused.module[new].name);
        let origins = &mut self.fused.origins;
        origins.entry(here.clone()).or_insert_with(|| name.clone());
        let held = self.prices.dtypes.get(name);
        note_dtype(&mut self.fused, new, held);
    }
}

/// The kernels.
impl Writer<'_> {
    fn write_kernel(&mut self, region: RegionId, kernel: KernelId) -> Written {
        let (groups, _) = &self.regions[&region];
        let (trial, stood) = extract(groups, kernel, self.prices.dtypes, self.prices.backend)?;
        let options = self.prices.options(groups, kernel);
        let made = self.made(&trial, &options).map_err(|why| {
            let name = &self.program[groups.group(kernel)[0]].name;
            let detail = format!("the kernel of {name} has no plan: {}", why.detail);
            Refusal::new(why.check, detail)
        })?;
        let name = kernel_name(groups, kernel, made.stack.is_some(), self.is_told);
        let mut inner = Inner {
            kernel: kernel_of(&made.planned.module),
            stood: by_name(&trial, stood),
            stands: HashMap::new(),
            made: &made,
        };
        let module = &made.planned.module;
        let body = &module[module[inner.kernel].regions[0]].operations;
        for &op in body {
            for value in module[op].all_input_values() {
                self.outside(&mut inner, value)?;
            }
        }
        let (name, ops) = self.write_body(&mut inner, body, &name, |op| groups.is_hosted(op))?;
        let function = module[inner.kernel].parent;
        let end = module[function].operations.last();
        let returned = end.map_or(vec![], |&end| module[end].named_values());
        for (old, (_, value)) in groups.gives(kernel).into_iter().zip(returned) {
            let new = self.outside(&mut inner, value)?;
            self.stand_for(old, new);
        }
        let to = &self.fused.module;
        let values = inner.stands.iter();
        let values = values.map(|(&old, &new)| (module[old].name.clone(), to[new].name.clone()));
        let is_computed = |op: &&(OpId, String)| !is_move(module, op.0);
        let stands = |value: ValueId| inner.stands[&value];
        let op_of = |op: OpId| {
            let result = module[op].results.first().map(|&value| stands(value));
            let made = result.and_then(|value| to.maker(value));
            made.expect("an op of a kernel gives something")
        };
        let own = to.maker(stands(module[inner.kernel].results[0]));
        self.fused.kernels.push(FusedKernel {
            op: own.expect("a kernel gives something"),
            nest: placed(&made.planned.nest, op_of, stands),
            name,
            main: groups.program[main_op(groups, kernel)].target,
            ops: {
                // A copy of one is the same op of the program.
                let computed = ops.iter().filter(is_computed);
                let once: IndexSet<String> = computed.map(|(_, name)| name.clone()).collect();
                once.into_iter().collect()
            },
            group: {
                let group = groups.group(kernel).iter();
                group.map(|&op| groups.program[op].name.clone()).collect()
            },
            names: values
                .chain(
                    ops.iter()
                        .map(|(op, name)| (module[*op].name.clone(), name.clone())),
                )
                .collect(),
            stood: inner.stood,
            made: made.clone(),
            region,
            kernel,
        });
        Ok(())
    }

    /// How a kernel is made and planned. The answers that fusion keeps have the price
    /// alone.
    fn made(&mut self, trial: &Trial, options: &PlanOptions) -> Written<Arc<Made>> {
        let text = text(trial, options);
        if let Some(made) = self.made.get(&text) {
            return Ok(made.clone());
        }
        let made = Arc::new(self.prices.make(trial, options)?);
        self.made.insert(text, made.clone());
        Ok(made)
    }

    /// The new value for one that stands beside a kernel: what it reads from the program,
    /// a view, or weights that are joined.
    fn outside(&mut self, inner: &mut Inner, value: ValueId) -> Result<ValueId> {
        let module = &inner.made.planned.module;
        if let Some(&new) = inner.stands.get(&value) {
            return Ok(new);
        }
        let maker = module.maker(value);
        let Some(op) = maker.filter(|&op| module[op].target != ops::GET_ATTR) else {
            let old = inner.origin(value).expect("an input is one of the program");
            let new = self.value(old)?;
            inner.stands.insert(value, new);
            return Ok(new);
        };
        if module[op].parent != module[inner.kernel].parent {
            // One of the kernel, which is written later.
            return Ok(value);
        }
        if joins(module, inner.kernel, value) {
            let new = self.derive(inner, value)?;
            inner.stands.insert(value, new);
            return Ok(new);
        }
        for value in module[op].all_input_values() {
            self.outside(inner, value)?;
        }
        let name = module[op].target.symbol();
        self.copy_inner(inner, op, name)?;
        Ok(inner.stands[&value])
    }

    fn copy_inner(&mut self, inner: &mut Inner, op: OpId, name: &str) -> Result<()> {
        let planned = &inner.made.planned;
        let to = &mut self.fused.module;
        let made = copy_op(&planned.module, op, to, &inner.stands, vec![], name)?;
        for (&old, new) in planned.module[op].results.iter().zip(made) {
            let held = planned.dtypes.get(&planned.module[old].name);
            note_dtype(&mut self.fused, new, held);
            inner.stands.insert(old, new);
        }
        Ok(())
    }

    /// Writes the kernel with its ops. Gives its name, and what the program calls them.
    fn write_body(
        &mut self,
        inner: &mut Inner,
        body: &[OpId],
        name: &str,
        is_hosted: impl Fn(OpId) -> bool,
    ) -> Result<(String, Vec<(OpId, String)>)> {
        let planned = &inner.made.planned;
        let mut names = vec![];
        self.fused.module.reserve_name(name);
        let region = self.fused.module.create_region(vec![]);
        let outer = self.fused.module.inserting_at_end(region);
        for &op in body {
            let own = inner.name_of(self.program, op, &is_hosted);
            if own != name {
                self.fused.module.claim_name(&own);
            }
            self.copy_inner(inner, op, &own)?;
            if planned.module[op].target != ops::YIELD {
                names.push((op, own));
            }
        }
        let to = &mut self.fused.module;
        to.inserting_at(outer);
        to.claim_name(name);
        let none = IndexMap::new();
        let made = to.create_node(ops::KERNEL, vec![], none, vec![region], vec![], name)?;
        let operation = to[made].clone();
        for (&old, new) in planned.module[inner.kernel]
            .results
            .iter()
            .zip(operation.results)
        {
            let held = planned.dtypes.get(&planned.module[old].name);
            note_dtype(&mut self.fused, new, held);
            inner.stands.insert(old, new);
        }
        Ok((operation.name, names))
    }

    /// Adds the parameter that ops ahead of a kernel make of others, and reads it.
    fn derive(&mut self, inner: &Inner, value: ValueId) -> Result<ValueId> {
        let planned = &inner.made.planned;
        let mut module = Module::default();
        let function = module.create_region(vec![]);
        module.inserting_at_end(function);
        let mut stands = HashMap::new();
        self.copy_joined(inner, value, &mut module, &mut stands)?;
        create_ours(&mut module, ops::RETURN, vec![stands[&value]], vec![])?;
        module.inserting_at_end(module.body);
        create_function(&mut module, function)?;
        let held = |(old, new): (&ValueId, &ValueId)| {
            let dtype = planned.dtypes.get(&planned.module[*old].name)?;
            Some((module[*new].name.clone(), dtype.clone()))
        };
        let dtypes = stands.iter().filter_map(held).collect();

        let typ = planned.module[value].typ.clone();
        let text = module.to_string();
        if let Some(&known) = self.joined.get(&text) {
            // Another kernel stacks the same weights alike.
            return Ok(known);
        }
        let known = |path: &str| {
            let parameters = [self.program.parameters(), self.fused.module.parameters()];
            self.stored.contains(path) || parameters.iter().any(|known| known.contains_key(path))
        };
        let first = inner
            .first_linear(self.program)
            .expect("a stack joins them");
        let operand = operand_of(&planned.module, inner.kernel, value);
        let name = format!("{}_stacked_{operand}", own_name(self.program, first));
        let numbered = (1..).map(|number| format!("{name}_{number}"));
        let mut paths = [name.clone()].into_iter().chain(numbered);
        // The value has the name too, by which later programs know the parameter.
        let is_free = |path: &String| !known(path) && self.fused.module.is_free_name(path);
        let path = paths.find(is_free).expect("one is free");
        self.fused.module.add_parameter(&path, typ, None)?;
        self.fused.parameters.push(Derived {
            path: path.clone(),
            module,
            dtypes,
        });
        // Ahead of a `cond` that is written now, so that what follows can read it too.
        let to = &mut self.fused.module;
        let outer = to.inserting_at_end(self.function);
        let read = vec![Arg::Str(path.clone())];
        let made = to.create_node(ops::GET_ATTR, read, IndexMap::new(), vec![], vec![], &path)?;
        to.inserting_at(outer);
        let new = to[made].results[0];
        let held = planned.dtypes.get(&planned.module[value].name);
        note_dtype(&mut self.fused, new, held);
        self.joined.insert(text, new);
        Ok(new)
    }

    /// Copies what makes a value of parameters into `to`.
    fn copy_joined(
        &self,
        inner: &Inner,
        value: ValueId,
        to: &mut Module,
        stands: &mut HashMap<ValueId, ValueId>,
    ) -> Result<()> {
        if stands.contains_key(&value) {
            return Ok(());
        }
        let module = &inner.made.planned.module;
        let (from, op) = match module.maker(value) {
            Some(op) => (module, op),
            None => {
                let old = inner.origin(value).expect("an input is one of the program");
                let op = self
                    .program
                    .maker(old)
                    .expect("a joined weight is a parameter");
                (self.program, op)
            }
        };
        for value in from[op].all_input_values() {
            self.copy_joined(inner, value, to, stands)?;
        }
        let made = copy_op(from, op, to, stands, vec![], &from[op].name)?;
        match module.maker(value) {
            Some(_) => stands.extend(module[op].results.iter().copied().zip(made)),
            None => drop(stands.insert(value, made[0])),
        }
        Ok(())
    }
}

/// A kernel that is written into the program.
struct Inner<'m> {
    made: &'m Made,
    kernel: OpId,
    /// As `FusedKernel` has it.
    stood: HashMap<String, ValueId>,
    /// By value of the module it was planned in, the one in the new program.
    stands: HashMap<ValueId, ValueId>,
}

impl Inner<'_> {
    /// The value of the program that one of the kernel is made for.
    fn origin(&self, value: ValueId) -> Option<ValueId> {
        let name = &self.made.planned.module[value].name;
        self.stood.get(self.made.made_for.get(name)?).copied()
    }

    /// The first of the linears that are one.
    fn first_linear(&self, program: &Module) -> Option<OpId> {
        let stack = self.made.stack.as_ref()?;
        program.maker(*self.stood.get(stack.linears.first()?)?)
    }

    /// What an op of the kernel is called in the program.
    fn name_of(&self, program: &Module, op: OpId, is_hosted: impl Fn(OpId) -> bool) -> String {
        let operation = &self.made.planned.module[op];
        if operation.target.is_matrix() {
            if let Some(first) = self.first_linear(program) {
                return stacked_name(program, first);
            }
        }
        let origin = operation
            .results
            .first()
            .and_then(|&value| self.origin(value));
        let origin = origin.and_then(|value| program.maker(value));
        let is_it = |op: &OpId| !is_hosted(*op) && program[*op].target == operation.target;
        match origin.filter(is_it) {
            Some(op) => program[op].name.clone(),
            None => operation.target.symbol().to_string(),
        }
    }
}

/// By name of a value of an extracted kernel, the first of the program it stands for.
pub fn by_name(trial: &Trial, stood: IdMap<ValueId, ValueId>) -> HashMap<String, ValueId> {
    let first_last: BTreeSet<_> = stood
        .into_iter()
        .map(|(old, new)| Reverse((old, new)))
        .collect();
    let names = first_last.into_iter();
    names
        .map(|Reverse((old, new))| (trial.module[new].name.clone(), old))
        .collect()
}

/// Whether a value beside a kernel is made of several that are joined ahead of it.
fn joins(module: &Module, kernel: OpId, value: ValueId) -> bool {
    let maker = module.maker(value).filter(|&op| op != kernel);
    maker.is_some_and(|op| {
        let mut read = module[op].all_input_values().into_iter();
        module[op].target == ops::CAT || read.any(|value| joins(module, kernel, value))
    })
}

pub fn is_move(module: &Module, op: OpId) -> bool {
    let operation = &module[op];
    operation.target == ops::CAT || !matches!(module.move_of(operation), Ok(None))
}

/// Which operand of the linear of a kernel a value is, seen through moves.
fn operand_of(module: &Module, kernel: OpId, value: ValueId) -> &'static str {
    let body = &module[module[kernel].regions[0]].operations;
    let linears = body.iter().filter(|&&op| module[op].target.is_matrix());
    let mut operands = linears.flat_map(|&op| module[op].named_values());
    let leads = |mut read: ValueId| loop {
        if read == value {
            return true;
        }
        match module.maker(read).map(|op| &module[op]) {
            Some(op) if matches!(module.move_of(op), Ok(Some(_))) => {
                read = op.all_input_values()[0]
            }
            _ => return false,
        }
    };
    let name = operands
        .find(|&(_, read)| leads(read))
        .map(|(name, _)| name);
    let known = WEIGHTS.into_iter().find(|known| Some(*known) == name);
    known.unwrap_or(WEIGHTS[0])
}

/// The steps of a region, each behind those it waits for, and else as they stand.
fn in_order(groups: &Groups) -> Result<Vec<Step>> {
    let steps = groups.steps();
    let mut ahead: HashMap<Step, usize> = HashMap::new();
    for behind in steps.iter().map(|&step| groups.behind(step)) {
        for step in behind.into_iter().collect::<HashSet<_>>() {
            *ahead.entry(step).or_default() += 1;
        }
    }
    let stand = |step: Step| Reverse((groups.stand_of(step), step));
    let free = steps.iter().filter(|step| !ahead.contains_key(step));
    let mut open: BinaryHeap<_> = free.map(|&step| stand(step)).collect();
    let mut order = vec![];
    while let Some(Reverse((_, step))) = open.pop() {
        order.push(step);
        for next in groups.behind(step).into_iter().collect::<HashSet<_>>() {
            let left = ahead.get_mut(&next).expect("it waits for this one");
            *left -= 1;
            if *left == 0 {
                open.push(stand(next));
            }
        }
    }
    match order.len() == steps.len() {
        true => Ok(order),
        false => fail("kernels wait for each other"),
    }
}

/// Copies an op to the insert point of `to`, and gives its results.
fn copy_op(
    from: &Module,
    op: OpId,
    to: &mut Module,
    stands: &HashMap<ValueId, ValueId>,
    regions: Vec<RegionId>,
    name: &str,
) -> Result<Vec<ValueId>> {
    let operation = &from[op];
    if let (ops::GET_ATTR, [Arg::Str(path)]) = (operation.target, &operation.args[..]) {
        to.keep_parameter(path, from.parameters()[path].clone())?;
    }
    let stands = |value| Arg::Value(stands[&value]);
    let args = operation.args.iter().map(|arg| arg.with(&stands)).collect();
    let kwargs = operation.kwargs.iter();
    let kwargs = kwargs.map(|(name, arg)| (name.clone(), arg.with(&stands)));
    let types = match operation.target.schema().rule {
        // It tells them itself.
        Some(_) => vec![],
        None => {
            let returned = from.returned_values(operation)?.into_iter();
            returned.map(|value| from[value].typ.clone()).collect()
        }
    };
    let made = to.create_node(
        operation.target,
        args,
        kwargs.collect(),
        regions,
        types,
        name,
    )?;
    Ok(to[made].results.clone())
}

fn note_dtype(fused: &mut Fused, new: ValueId, held: Option<&String>) {
    if let Some(held) = held {
        let name = fused.module[new].name.clone();
        fused.dtypes.insert(name, held.clone());
    }
}
