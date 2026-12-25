//! The loop nest of a kernel: its buffers, the loop over its tiles, and the
//! copies before, in and after it.
use super::index::{number, Index, Room, Scalar, Types};
use super::sparse::{Matrix, Tables};
use crate::hardware::ceil;
use crate::plan::{
    self, BufferId, Condition, Dim, Dims, DmaCopy, Few, Held, Loops, Operand, Order, PartCopy,
    PassOp, Plan, Steps, Test, Tile, TileOp, Units, Window,
};
use crate::planner::answer::{arguments, computed, target};
use crate::program::{
    Arg, Args, Arithmetic, Bank, Cut, Dtype, Memory, Op, OpId, OpKind, Pass, Planned, Program,
    Source, Value, ValueId,
};
use crate::refusal::Refusal;
use std::collections::HashMap;
use Arithmetic::*;

/// The slot dim of a buffer, in front of those of its tile.
pub const SLOT: usize = 0;

/// Builds the nest of a kernel. Returns its ops, which stand in the kernel's
/// place: its results are the kernel's. `tables` are those of the sparse
/// matrices that kernels before it packed.
pub fn nest(
    program: &mut Program,
    kernel: OpId,
    tables: &mut Tables,
) -> Result<Vec<OpId>, Refusal> {
    let op = &mut program[kernel];
    let (layer, name) = (op.layer, op.name.clone());
    let OpKind::Kernel(planned) = std::mem::replace(&mut op.kind, OpKind::Other) else {
        return Err(Refusal::invalid(format!("{name} is no kernel with a plan")));
    };
    let read = op.operands().collect();
    let results = op.results.clone();
    check(&planned.plan).map_err(|e| e.under(&name))?;
    let mut index = Index::new(program, layer);
    let mut nest = Nest::new(&planned, read)?;
    nest.allocate_sparse(&name, &results, &mut index, tables)?;
    nest.allocate(&results, &mut index)?;
    let loads = nest.first_loads(&mut index)?;
    let ended = nest.sweep(&mut index, loads)?;
    nest.last_stores(&mut index, &ended)?;
    nest.store_table(&mut index)?;
    Ok(index.finish(&results))
}

/// Refuses what no nest is built for.
fn check(plan: &Plan) -> Result<(), Refusal> {
    let refuse = |what: &str| Err(Refusal::unbuilt(format!("{what} is not built")));
    for (id, buffer) in plan.buffers.iter().enumerate() {
        if buffer.load.is_some() && plan.loads_ahead(buffer) > 1 {
            return refuse("a load of two or more tiles ahead");
        }
        let moves = (0..plan.loops.len()).any(|at| plan.advance(&buffer.tile, at).is_some());
        let gathered = |sparse: &plan::Sparse| [sparse.data, sparse.indices].contains(&id);
        if buffer.slots > 1 && !moves && !plan.sparse.as_ref().is_some_and(gathered) {
            return refuse("a second slot for a tile that no loop moves");
        }
    }
    Ok(())
}

/// An input's tile and the copy that fills it.
struct Input<'a> {
    buffer: BufferId,
    load: &'a DmaCopy,
    when: Loaded,
}
#[derive(PartialEq)]
enum Loaded {
    /// Before the loop: no loop moves its block.
    Once,
    /// On every step.
    Always,
    /// On these steps only: its slots hold all the blocks its inner loops come
    /// back to.
    Kept(Steps),
    /// When its block changes. The loop counts the blocks loaded and read.
    Counted,
}
impl Input<'_> {
    fn counts(&self) -> bool {
        matches!(self.when, Loaded::Once | Loaded::Counted)
    }
}

/// A result's tile, or its part of a tile, and the copy that sends it.
struct Output<'a> {
    buffer: BufferId,
    part: Option<&'a Window>,
    store: &'a DmaCopy,
    tile: &'a Tile,
    /// The whole result in DRAM.
    into: ValueId,
    /// Each step finishes a tile.
    always: bool,
    /// The loops around may come back to a tile: it is stored on the last visit.
    last_visit: Steps,
}

/// One index per loop.
pub type Indices = Vec<Scalar>;

pub struct Nest<'a> {
    pub planned: &'a Planned,
    lengths: Vec<i64>,
    given: Vec<Option<ValueId>>,
    /// By buffer.
    pub buffers: Vec<ValueId>,
    /// The sparse matrix it packs or reads.
    pub matrix: Option<Matrix>,
    inputs: Vec<Input<'a>>,
    outputs: Vec<Output<'a>>,
}

/// A step and those around it.
struct Step {
    number: Scalar,
    now: Indices,
    next: Indices,
    before: Indices,
    last: Scalar,
}

/// What a kernel is given, by its inputs: a second read of one is no operand of
/// its own, and a run of one, which stands behind them all, is given nothing:
/// its load names the whole.
pub fn given(kernel: &Program, read: Vec<ValueId>) -> Vec<Option<ValueId>> {
    let inputs = &kernel.main().inputs;
    let mut read = read.into_iter();
    let mut given: Vec<Option<ValueId>> = vec![];
    for &input in inputs {
        let value = match kernel.values[input].source {
            Source::SecondRead(first) => {
                let place = inputs.iter().position(|&v| v == first);
                place.and_then(|place| given.get(place).copied().flatten())
            }
            _ => read.next(),
        };
        given.push(value);
    }
    given
}

impl<'a> Nest<'a> {
    fn new(planned: &'a Planned, read: Vec<ValueId>) -> Result<Self, Refusal> {
        let plan = &planned.plan;
        let mut nest = Self {
            planned,
            lengths: plan.loops.iter().map(|l| l.steps).collect(),
            given: given(&planned.program, read),
            buffers: vec![0; plan.buffers.len()],
            matrix: None,
            inputs: vec![],
            outputs: vec![],
        };
        for (id, buffer) in plan.buffers.iter().enumerate() {
            if let Some(load) = &buffer.load {
                nest.inputs.push(Input {
                    buffer: id,
                    load,
                    when: nest.loaded(id, load)?,
                });
            }
        }
        // In the order the kernel first reads their tensors.
        let given = &nest.given;
        let place = |input: &Input| {
            let tensor = given[input.load.tensor];
            given.iter().position(|&other| other == tensor)
        };
        nest.inputs.sort_by_key(place);
        Ok(nest)
    }

    /// Writes the buffers: the results in DRAM, then the tiles.
    fn allocate(&mut self, results: &[ValueId], index: &mut Index) -> Result<(), Refusal> {
        let plan = self.plan();
        let whole = plan.buffers.iter().enumerate();
        let whole = whole.filter_map(|(id, b)| Some((id, None, b.store.as_ref()?)));
        let passes = plan.order.iter().flat_map(|&id| &plan.passes[id].stores);
        let parts = passes.map(|part| (part.buffer, Some(&part.part), &part.copy));
        let mut stores: Vec<_> = whole.chain(parts).collect();
        // The pieces of one result, first to last.
        stores.sort_by_key(|(.., store)| {
            let start = store.moves.place.map(|place| place.start.to_vec());
            (store.tensor, start.unwrap_or_default())
        });
        for (id, part, store) in stores {
            let into = results[store.tensor];
            if self.outputs.iter().all(|output| output.into != into) {
                self.allocate_result(store, id, into, index)?;
            }
            let tile = store.tile(&plan.buffers[id]);
            self.outputs.push(Output {
                buffer: id,
                part,
                store,
                tile,
                into,
                always: store.on.is_empty() && self.moves_every_step(tile),
                last_visit: self.last_visit(id, store)?,
            });
        }
        let loaded = self.inputs.iter().map(|input| input.buffer);
        let stored = self.outputs.iter().filter(|output| output.part.is_none());
        let stored = stored.map(|output| output.buffer);
        let other = (0..plan.buffers.len()).filter(|&id| self.is_scratch(id));
        let tiles = loaded.chain(stored).chain(other);
        let tiles: Vec<_> = tiles.filter(|&id| !self.is_of_matrix(id)).collect();
        for id in tiles {
            self.allocate_tile(id, index)?;
        }
        Ok(())
    }

    /// The tensor in DRAM of an input of the kernel.
    pub fn given(&self, input: usize) -> Result<ValueId, Refusal> {
        let given = self.given.get(input).copied().flatten();
        given.ok_or_else(|| Refusal::invalid("a kernel lacks an operand"))
    }

    fn allocate_result(
        &self,
        store: &DmaCopy,
        from: BufferId,
        into: ValueId,
        index: &mut Index,
    ) -> Result<(), Refusal> {
        let kernel = &self.planned.program;
        let result = kernel.main().results[store.tensor].id();
        let shape = match (store.moves.place, store.moves.seen_as, result) {
            (Some(place), ..) => place.whole.to_vec(),
            (None, Some(shape), _) => shape.to_vec(),
            (None, None, Some(result)) => kernel.shape(result).to_vec(),
            (None, None, None) => vec![],
        };
        let buffer = &self.planned.plan.buffers[from];
        let types = (buffer.computed_as, stored_as(self.planned, from));
        let (computed_as, stored_as) = store.other_types.unwrap_or(types);
        let types = Types {
            computed_as,
            stored_as,
        };
        index.allocate(into, shape, types);
        Ok(())
    }

    pub fn allocate_tile(&mut self, id: BufferId, index: &mut Index) -> Result<(), Refusal> {
        let plan = &self.planned.plan;
        let buffer = &plan.buffers[id];
        let tile = sizes(&buffer.tile);
        // The dtype arithmetic on the input uses, whatever its tile's.
        let computed_as = match &buffer.load {
            Some(load) => index.program.values[self.given(load.tensor)?].computed_as,
            None => buffer.computed_as,
        };
        let group = buffer.bank_group;
        let before = plan.buffers[..id].iter().filter(|b| b.bank_group == group);
        self.buffers[id] = index.allocate_tile(Room {
            tile: &tile,
            slots: self.has_slots(id).then_some(buffer.slots),
            types: Types {
                computed_as,
                stored_as: stored_as(self.planned, id),
            },
            bank: group.map(|group| Bank {
                group: group as i64,
                place: before.count() as i64,
            }),
            spare: plan.spare(id),
        });
        Ok(())
    }

    pub fn plan(&self) -> &'a Plan {
        &self.planned.plan
    }

    /// Whether the sparse matrix brings this buffer.
    fn is_of_matrix(&self, id: BufferId) -> bool {
        self.matrix
            .as_ref()
            .is_some_and(|matrix| matrix.tiles.contains(&id))
    }
    /// Neither loaded nor stored whole.
    fn is_scratch(&self, id: BufferId) -> bool {
        let buffer = &self.plan().buffers[id];
        buffer.load.is_none() && buffer.store.is_none()
    }
    fn has_slots(&self, id: BufferId) -> bool {
        self.plan().buffers[id].slots > 1 || !self.is_scratch(id)
    }

    /// The innermost loop of more than one step brings another block each time.
    fn moves_every_step(&self, tile: &Tile) -> bool {
        let inner = self.lengths.iter().rposition(|&steps| steps > 1);
        inner.is_some_and(|inner| self.plan().advance(tile, inner) == Some(1))
    }

    fn loaded(&self, id: BufferId, load: &DmaCopy) -> Result<Loaded, Refusal> {
        let plan = self.plan();
        let buffer = &plan.buffers[id];
        if (0..self.lengths.len()).all(|at| plan.advance(&buffer.tile, at).is_none()) {
            return Ok(Loaded::Once);
        }
        let steps = plan.load_steps(buffer, load)?;
        if steps.is_empty() {
            return Ok(Loaded::Always);
        }
        let single = plan::Buffer {
            slots: 1,
            ..*buffer
        };
        if steps == plan.load_steps(&single, load)? {
            return Ok(Loaded::Counted);
        }
        let told = |condition: &Condition| {
            let mut movers = buffer.tile.iter().flat_map(|dim| self.movers(dim));
            let every = movers.find(|&(at, _)| condition.loops == Loops::one(at));
            Condition {
                test: every.map_or(condition.test, |(_, every)| Test::Starts(every)),
                ..*condition
            }
        };
        // Outermost loop first.
        Ok(Loaded::Kept(Few::collect(steps.iter().rev().map(told))?))
    }

    /// The conditions on a step to be the last visit to a tile that is stored:
    /// those on the loops around one that moves the tile. Inside of these, the
    /// next step has another tile.
    fn last_visit(&self, id: BufferId, store: &DmaCopy) -> Result<Steps, Refusal> {
        let plan = self.plan();
        let buffer = &plan.buffers[id];
        let moves = |&at: &usize| plan.advance(store.tile(buffer), at).is_some();
        let inner = (0..self.lengths.len()).rev().find(moves).unwrap_or(0);
        // The log has them for the loops too that the store's own conditions name.
        let always = DmaCopy {
            on: Steps::default(),
            ..*store
        };
        let steps = plan.store_steps(buffer, &always)?;
        let around = |c: &Condition| c.loops.iter().all(|at| at < inner);
        Few::collect(steps.iter().copied().filter(around))
    }

    /// The loops that move a dim to its next block, outermost first, and after
    /// how many steps of each. The only loop of a dim is one even when the dim
    /// keeps its block all along: the log has that arithmetic.
    fn movers<'b>(&'b self, dim: &'b Dim) -> impl Iterator<Item = (usize, i64)> + 'b {
        let alone = dim.loops.iter().count() == 1;
        let loops = dim.loops.iter().filter(|_| !dim.stretched);
        let every = loops.map(|at| (at, self.plan().stays(dim, at)));
        every.filter(move |&(at, every)| {
            let steps = self.lengths[at];
            every < steps || alone && steps > 1
        })
    }
}

/// The arithmetic on the steps.
impl Nest<'_> {
    fn step(&self, index: &mut Index, number: Scalar) -> Step {
        let steps = Scalar::Int(self.plan().steps());
        let now = index.unravel(number, &self.lengths);
        let after = index.number(Add, number, Scalar::Int(1));
        let next = index.unravel(after, &self.lengths);
        let behind = index.number(Sub, number, Scalar::Int(1));
        Step {
            number,
            now,
            next,
            before: index.unravel(behind, &self.lengths),
            last: index.number(GreaterOrEqual, after, steps),
        }
    }

    /// The index of some loops together.
    pub fn index_of(&self, index: &mut Index, loops: Loops, at: &Indices) -> Scalar {
        let (mut place, mut count) = (Scalar::Int(0), 1);
        for position in loops.iter().rev() {
            let part = index.number(Mul, at[position], Scalar::Int(count));
            place = index.number(Add, place, part);
            count *= self.lengths[position];
        }
        place
    }

    /// Whether all conditions hold at these indices.
    fn holds(&self, index: &mut Index, steps: &Steps, at: &Indices) -> Scalar {
        let mut all = Scalar::Bool(true);
        for condition in steps.iter() {
            let place = self.index_of(index, condition.loops, at);
            let test = test(index, condition.test, place);
            all = index.both(all, test);
        }
        all
    }

    /// Whether two steps use different blocks.
    fn changes(&self, index: &mut Index, tile: &Tile, from: &Indices, to: &Indices) -> Scalar {
        let mut any = Scalar::Bool(false);
        for (at, every) in tile.iter().flat_map(|dim| self.movers(dim)) {
            let [a, b] = [from, to].map(|x| index.number(FloorDiv, x[at], Scalar::Int(every)));
            let other = index.number(NotEqual, a, b);
            any = index.number(Or, any, other);
        }
        any
    }

    /// Whether this step is the last on its block.
    fn finishes(&self, index: &mut Index, tile: &Tile, step: &Step) -> Scalar {
        let changes = self.changes(index, tile, &step.now, &step.next);
        index.number(Or, changes, step.last)
    }

    /// `condition`, on the last of the visits to an output's tile.
    fn on_last_visit(
        &self,
        index: &mut Index,
        condition: Scalar,
        output: &Output,
        at: &Indices,
    ) -> Scalar {
        let last = self.holds(index, &output.last_visit, at);
        index.both(condition, last)
    }

    /// Where a tile's block starts, by dim of the tile.
    fn starts(
        &self,
        index: &mut Index,
        tile: &Tile,
        pitch: Option<Dims>,
        at: &Indices,
    ) -> Vec<Scalar> {
        let block = |dim: &Dim| {
            let mut block = Scalar::Int(0);
            for (position, every) in self.movers(dim) {
                let count = Scalar::Int(self.lengths[position] / every);
                let part = index.number(FloorDiv, at[position], Scalar::Int(every));
                block = index.number(Mul, block, count);
                block = index.number(Add, block, part);
            }
            block
        };
        let blocks: Vec<_> = tile.iter().map(block).collect();
        let start = |(d, (dim, mut block)): (usize, (&Dim, Scalar))| {
            if let Some(wrap) = dim.wrap {
                block = index.number(Mod, block, Scalar::Int(wrap));
            }
            let pitch = pitch.map_or(dim.size, |pitch| pitch[d]);
            index.number(Mul, block, Scalar::Int(pitch))
        };
        tile.iter().zip(blocks).enumerate().map(start).collect()
    }

    /// The slot that holds a kept input's block: its blocks are counted, the
    /// inner loops fastest, over the loops whose blocks the slots hold and all
    /// loops around those.
    fn kept_slot(&self, index: &mut Index, id: BufferId, at: &Indices) -> Scalar {
        let buffer = &self.plan().buffers[id];
        let slots = buffer.slots;
        let (mut slot, mut most, mut blocks) = (Scalar::Int(0), 0, 1);
        for (position, &steps) in self.lengths.iter().enumerate().rev() {
            let every = match blocks > slots {
                true => Some(1),
                false => self.plan().advance(&buffer.tile, position),
            };
            let Some(every) = every.filter(|_| steps > 1) else {
                continue;
            };
            let apart = blocks % slots;
            blocks *= ceil(steps, every);
            if apart == 0 {
                continue;
            }
            let block = index.number(FloorDiv, at[position], Scalar::Int(every));
            let block = index.number(Mul, block, Scalar::Int(apart));
            slot = index.number(Add, slot, block);
            most += (ceil(steps, every) - 1) * apart;
        }
        match most < slots {
            true => slot,
            false => index.number(Mod, slot, Scalar::Int(slots)),
        }
    }
}

fn test(index: &mut Index, test: Test, place: Scalar) -> Scalar {
    match test {
        Test::Is(n) => index.number(Equal, place, Scalar::Int(n)),
        Test::Above(n) => index.number(Greater, place, Scalar::Int(n)),
        Test::Below(n) => index.number(Less, place, Scalar::Int(n)),
        Test::Starts(n) => {
            let past = index.number(Mod, place, Scalar::Int(n));
            index.number(Equal, past, Scalar::Int(0))
        }
    }
}

/// The copies.
impl Nest<'_> {
    /// One slot of a buffer.
    pub fn pick(&self, index: &mut Index, id: BufferId, slot: Scalar) -> Result<ValueId, Refusal> {
        if !self.has_slots(id) {
            return Ok(self.buffers[id]);
        }
        let mut counts = sizes(&self.plan().buffers[id].tile);
        counts.insert(SLOT, 1);
        let mut starts = vec![Scalar::Int(0); counts.len()];
        starts[SLOT] = slot;
        let steps = vec![1; counts.len()];
        index.window(self.buffers[id], &starts, &counts, &steps, Some(SLOT))
    }

    /// Copies the block at these indices into a tile, or a part of one.
    fn load(
        &self,
        index: &mut Index,
        load: &DmaCopy,
        tile: &Tile,
        mut into: ValueId,
        at: &Indices,
    ) -> Result<(), Refusal> {
        let moves = &load.moves;
        let mut from = self.given(load.tensor)?;
        let landed = moves.landed.as_ref().unwrap_or(tile);
        if moves.landed.is_some() {
            into = index.view(into, &sizes(landed))?;
        }
        if let Some(shape) = moves.seen_as {
            from = index.view(from, &shape)?;
        }
        let starts = self.starts(index, landed, moves.pitch, at);
        let mut starts = in_dram_order(moves.order, starts);
        if let Some(window) = &moves.window {
            let shifts = moves.pad.is_none() && window.step.iter().all(|&step| step == 1);
            let first: Vec<_> = window.start.iter().map(|s| Scalar::Int(s.at)).collect();
            if shifts {
                for (start, first) in starts.iter_mut().zip(first) {
                    *start = index.number(Add, *start, first);
                }
            } else if window.start.iter().any(|start| start.at < 0) {
                // The blocks count from the cat's first element, and no window
                // starts in front of its tensor.
                return Err(Refusal::unbuilt(
                    "a padded or strided load of a piece behind others of a cat is not built",
                ));
            } else {
                from = index.window(from, &first, &window.count, &window.step, None)?;
            }
        }
        let mut args = copied(index, from, into, starts);
        if moves.order.is_some() || moves.pad.is_some() {
            let order = moves.order.map_or(Arg::None, listed);
            args.extend([("counter", Arg::None), ("permutation", order)]);
        }
        if let Some(pad) = moves.pad {
            let before = in_dram_order(moves.order, pad.before.to_vec());
            args.extend([
                ("padding", Arg::ints(&before)),
                ("value", Arg::Float(pad.fill)),
            ]);
        }
        index.write("voyager.async_load.default", Args::positional(args), vec![])?;
        Ok(())
    }

    fn load_input(
        &self,
        index: &mut Index,
        input: &Input,
        slot: Scalar,
        at: &Indices,
    ) -> Result<(), Refusal> {
        let into = self.pick(index, input.buffer, slot)?;
        let tile = &self.plan().buffers[input.buffer].tile;
        self.load(index, input.load, tile, into, at)
    }

    /// The slot of the tile an output counts as this one.
    fn slot_of(&self, index: &mut Index, output: &Output, tile: Scalar) -> Scalar {
        let slots = self.plan().buffers[output.buffer].slots;
        index.number(Mod, tile, Scalar::Int(slots))
    }

    /// The tile an output is stored from, in a slot of its buffer.
    fn stored_tile(
        &self,
        index: &mut Index,
        output: &Output,
        slot: Scalar,
        at: &Indices,
    ) -> Result<ValueId, Refusal> {
        let buffer = &self.plan().buffers[output.buffer];
        let whole = self.pick(index, output.buffer, slot)?;
        let Some(part) = output.part else {
            return Ok(whole);
        };
        let first = part.start.iter().all(|start| start.at == 0);
        let elements: i64 = part.count.iter().product();
        let window = match buffer.store.is_some() && first && elements == buffer.elements() {
            true => whole,
            false => self.part(index, whole, part, at)?,
        };
        index.view(window, &sizes(output.tile))
    }

    /// A window of a tile at these indices.
    fn part(
        &self,
        index: &mut Index,
        tile: ValueId,
        part: &Window,
        at: &Indices,
    ) -> Result<ValueId, Refusal> {
        let starts = part.start.iter().map(|start| match start.moves {
            None => Scalar::Int(start.at),
            Some((position, by)) => {
                let moved = index.number(Mul, at[position], Scalar::Int(by));
                index.number(Add, moved, Scalar::Int(start.at))
            }
        });
        let starts: Vec<_> = starts.collect();
        index.window(tile, &starts, &part.count, &part.step, None)
    }

    fn store(
        &self,
        index: &mut Index,
        output: &Output,
        tile: ValueId,
        at: &Indices,
    ) -> Result<(), Refusal> {
        let moves = &output.store.moves;
        let starts = self.starts(index, output.tile, moves.pitch, at);
        let mut starts = in_dram_order(moves.order, starts);
        if let Some(place) = moves.place {
            for (start, &first) in starts.iter_mut().zip(place.start.iter()) {
                *start = index.number(Add, *start, Scalar::Int(first));
            }
        }
        let mut args = copied(index, tile, output.into, starts);
        if let Some(order) = moves.order {
            let none = [("counter", Arg::None), ("count", Arg::None)];
            args.extend(none);
            args.push(("permutation", listed(order)));
        }
        index.write(
            "voyager.async_store.default",
            Args::positional(args),
            vec![],
        )?;
        Ok(())
    }
}

/// The arguments loads and stores share.
pub fn copied(
    index: &Index,
    from: ValueId,
    into: ValueId,
    starts: Vec<Scalar>,
) -> Vec<(&'static str, Arg)> {
    let starts = starts
        .into_iter()
        .map(|start| index.told(start).into())
        .collect();
    vec![
        ("src", Arg::Value(from)),
        ("dst", Arg::Value(into)),
        ("offsets", Arg::List(starts)),
    ]
}

fn listed(order: Order) -> Arg {
    Arg::List(order.iter().map(|&dim| Arg::Int(dim as i64)).collect())
}

/// What is given by dim of a tile, by dim of the tensor in DRAM.
pub fn in_dram_order<T: Clone>(order: Option<Order>, items: Vec<T>) -> Vec<T> {
    let Some(order) = order else {
        return items;
    };
    let mut moved = items.clone();
    for (item, &dim) in items.into_iter().zip(order.iter()) {
        moved[dim] = item;
    }
    moved
}

fn sizes(tile: &Tile) -> Vec<i64> {
    tile.iter().map(|dim| dim.size).collect()
}

/// The steps.
impl Nest<'_> {
    /// Loads before the loop what never changes and the first tile of what is
    /// loaded ahead. Returns how many tiles of each counted input it loads.
    fn first_loads(&self, index: &mut Index) -> Result<Vec<Scalar>, Refusal> {
        let plan = self.plan();
        let start = vec![Scalar::Int(0); self.lengths.len()];
        let mut counts = vec![];
        for input in &self.inputs {
            let ahead = plan.loads_ahead(&plan.buffers[input.buffer]) > 0;
            let loads = match input.when {
                Loaded::Once => true,
                _ => ahead && plan.runs(&input.load.on, &Default::default()),
            };
            if loads {
                self.load_input(index, input, Scalar::Int(0), &start)?;
            }
            if input.counts() {
                counts.push(Scalar::Int(loads.into()));
            }
        }
        Ok(counts)
    }

    /// Writes the loop. Returns what it ends with: the steps, and how many
    /// tiles of each output are finished.
    fn sweep(&self, index: &mut Index, loads: Vec<Scalar>) -> Result<Vec<Scalar>, Refusal> {
        let counted = loads.len();
        let mut carried = vec![Scalar::Int(0)];
        carried.extend(loads);
        carried.resize(1 + 2 * counted + self.outputs.len(), Scalar::Int(0));
        let mut ended = index.repeat(0..self.plan().steps(), carried, |index, carried| {
            let (loads, rest) = carried[1..].split_at(counted);
            let (reads, done) = rest.split_at(counted);
            self.body(index, carried[0], loads, reads, done)
        })?;
        ended.drain(1..1 + 2 * counted);
        Ok(ended)
    }

    /// One step: loads, passes, stores.
    fn body(
        &self,
        index: &mut Index,
        number: Scalar,
        loads: &[Scalar],
        reads: &[Scalar],
        done: &[Scalar],
    ) -> Result<Vec<Scalar>, Refusal> {
        let step = self.step(index, number);
        self.name_slots(index, number);
        // A load into a part of a tile has to know the slots.
        let mut passes = self.plan().order.iter();
        let early = passes.any(|&id| !self.plan().passes[id].loads.is_empty());
        let mut slots = match early {
            true => Some(self.slots(index, &step, reads, done)?),
            false => None,
        };
        let mut loads = loads.to_vec();
        let mut count = loads.iter_mut();
        for (place, input) in self.inputs.iter().enumerate() {
            self.load_parts(index, place, slots.as_ref(), &step.now)?;
            let count = if input.counts() { count.next() } else { None };
            self.load_step(index, input, &step, count)?;
        }
        self.load_parts(index, self.inputs.len(), slots.as_ref(), &step.now)?;
        let mut slots = match slots.take() {
            Some(slots) => slots,
            None => self.slots(index, &step, reads, done)?,
        };
        self.gather(index, &mut slots.tiles, &step.now)?;
        for &id in &self.plan().order {
            let pass = &self.plan().passes[id];
            let runs = self.holds(index, &pass.on, &step.now);
            index.when(runs, |index| {
                self.pass(index, pass, &slots.tiles, &step.now)
            })?;
        }
        self.pack(index, &slots.tiles, &step.now)?;
        let mut finished = vec![];
        for (at, output) in self.outputs.iter().enumerate() {
            finished.push(match self.plan().store_lag {
                0 => self.store_now(index, output, &step, done[at], slots.stored[at])?,
                _ => self.store_before(index, output, &step, done[at])?,
            });
        }
        let mut read = vec![];
        for (input, &count) in self.inputs.iter().filter(|i| i.counts()).zip(reads) {
            let tile = &self.plan().buffers[input.buffer].tile;
            let changes = self.changes(index, tile, &step.now, &step.next);
            let ends = index.number(Or, step.last, changes);
            let runs = self.holds(index, &input.load.on, &step.now);
            let ends = index.both(ends, runs);
            read.push(index.count_if(ends, count));
        }
        let next = index.number(Add, number, Scalar::Int(1));
        Ok([vec![next], loads, read, finished].concat())
    }

    /// The numbers the loads and the slots of a step start from.
    fn name_slots(&self, index: &mut Index, number: Scalar) {
        let plan = self.plan();
        let loaded = self.inputs.iter().map(|input| input.buffer);
        let stored = self.outputs.iter().filter(|output| output.part.is_none());
        let mut seen = vec![];
        for id in loaded.chain(stored.map(|output| output.buffer)) {
            let buffer = &plan.buffers[id];
            if seen.contains(&buffer.slots) {
                continue;
            }
            seen.push(buffer.slots);
            index.number(Mod, number, Scalar::Int(buffer.slots));
            let ahead = plan.loads_ahead(buffer);
            self.exists(index, number, ahead);
            if ahead == 0 {
                index.number(Equal, number, Scalar::Int(0));
            }
        }
    }

    /// Whether there is a step so many steps ahead.
    fn exists(&self, index: &mut Index, number: Scalar, ahead: i64) -> Scalar {
        let then = index.number(Add, number, Scalar::Int(ahead));
        index.number(Less, then, Scalar::Int(self.plan().steps()))
    }

    /// Loads an input's tile for this step, or for the next one.
    fn load_step(
        &self,
        index: &mut Index,
        input: &Input,
        step: &Step,
        count: Option<&mut Scalar>,
    ) -> Result<(), Refusal> {
        let buffer = &self.plan().buffers[input.buffer];
        let slots = Scalar::Int(buffer.slots);
        let ahead = self.plan().loads_ahead(buffer);
        let (from, to) = match ahead {
            0 => (&step.before, &step.now),
            _ => (&step.now, &step.next),
        };
        let exists = match ahead {
            0 => Scalar::Bool(true),
            _ => self.exists(index, step.number, ahead),
        };
        let (slot, loads) = match &input.when {
            Loaded::Once => return Ok(()),
            Loaded::Always => {
                let then = index.number(Add, step.number, Scalar::Int(ahead));
                (index.number(Mod, then, slots), exists)
            }
            Loaded::Kept(steps) => {
                let slot = self.kept_slot(index, input.buffer, to);
                let starts = self.holds(index, steps, to);
                (slot, index.both(exists, starts))
            }
            Loaded::Counted => {
                let Some(count) = count else {
                    return Err(Refusal::invalid("a counted input has no count"));
                };
                let slot = index.number(Mod, *count, slots);
                let changes = self.changes(index, &buffer.tile, from, to);
                let loads = match ahead {
                    0 => {
                        let first = index.number(Equal, step.number, Scalar::Int(0));
                        index.number(Or, first, changes)
                    }
                    _ => index.both(exists, changes),
                };
                let runs = self.holds(index, &input.load.on, to);
                let loads = index.both(loads, runs);
                *count = index.count_if(loads, *count);
                (slot, loads)
            }
        };
        index.when(loads, |index| self.load_input(index, input, slot, to))
    }

    /// The loads into parts of tiles that stand in front of an input's load:
    /// those of each pass before the first tile that no earlier pass reads.
    fn load_parts(
        &self,
        index: &mut Index,
        place: usize,
        slots: Option<&Slots>,
        at: &Indices,
    ) -> Result<(), Refusal> {
        let plan = self.plan();
        let Some(slots) = slots else {
            return Ok(());
        };
        for (nth, &id) in plan.order.iter().enumerate() {
            let pass = &plan.passes[id];
            let waits = |input: &Input| {
                let reads = |&id: &usize| tiles_read(&plan.passes[id]).any(|b| b == input.buffer);
                !plan.order[..nth].iter().any(reads)
            };
            let first = self.inputs.iter().position(waits);
            if first.unwrap_or(self.inputs.len()) != place {
                continue;
            }
            for PartCopy { buffer, part, copy } in &pass.loads {
                let loads = self.holds(index, &copy.on, at);
                index.when(loads, |index| {
                    let into = self.part(index, slots.tiles[*buffer], part, at)?;
                    self.load(index, copy, copy.tile(&plan.buffers[*buffer]), into, at)
                })?;
            }
        }
        Ok(())
    }

    /// The tile each buffer holds on a step.
    fn slots(
        &self,
        index: &mut Index,
        step: &Step,
        reads: &[Scalar],
        done: &[Scalar],
    ) -> Result<Slots, Refusal> {
        let plan = self.plan();
        let mut tiles = self.buffers.clone();
        let mut reads = reads.iter();
        for input in &self.inputs {
            let slots = Scalar::Int(plan.buffers[input.buffer].slots);
            let slot = match input.when {
                Loaded::Always => index.number(Mod, step.number, slots),
                Loaded::Kept(_) => self.kept_slot(index, input.buffer, &step.now),
                Loaded::Once | Loaded::Counted => {
                    let count = *reads.next().unwrap_or(&Scalar::Int(0));
                    index.number(Mod, count, slots)
                }
            };
            tiles[input.buffer] = self.pick(index, input.buffer, slot)?;
        }
        let mut stored = vec![];
        for (output, &count) in self.outputs.iter().zip(done) {
            let slot = self.slot_of(index, output, count);
            if output.part.is_some() && plan.store_lag > 0 {
                continue;
            }
            let tile = self.stored_tile(index, output, slot, &step.now)?;
            if output.part.is_none() {
                tiles[output.buffer] = tile;
            }
            stored.push(tile);
        }
        let scratch = (0..tiles.len()).filter(|&id| self.is_scratch(id) && !self.is_of_matrix(id));
        for id in scratch {
            let slot = self.scratch_slot(index, id, step.number, done);
            tiles[id] = self.pick(index, id, slot)?;
        }
        Ok(Slots { tiles, stored })
    }

    /// The slot of a tile that stays on the chip: that of the first output
    /// stored from it, else the next one whenever its block changes.
    fn scratch_slot(
        &self,
        index: &mut Index,
        id: BufferId,
        number: Scalar,
        done: &[Scalar],
    ) -> Scalar {
        let buffer = &self.plan().buffers[id];
        let slots = Scalar::Int(buffer.slots);
        let stored = self.outputs.iter().position(|output| output.buffer == id);
        if let Some(at) = stored {
            return index.number(Mod, done[at], slots);
        }
        let mut inside = 1;
        for (at, &steps) in self.lengths.iter().enumerate().rev() {
            if let Some(every) = self.plan().advance(&buffer.tile, at) {
                let block = index.number(FloorDiv, number, Scalar::Int(every * inside));
                return index.number(Mod, block, slots);
            }
            inside *= steps;
        }
        Scalar::Int(0)
    }

    /// Whether the count of an output's tiles goes on: every output stored from
    /// one tile stays on its slot, on whatever steps it is stored.
    fn counts(&self, index: &mut Index, output: &Output, step: &Step) -> Scalar {
        let ends = self.finishes(index, output.tile, step);
        let shares = output.part.is_some() && self.plan().buffers[output.buffer].slots > 1;
        if shares {
            return ends;
        }
        let runs = self.holds(index, &output.store.on, &step.now);
        index.both(ends, runs)
    }

    /// Stores the tile this step finishes. Returns the count of finished ones.
    fn store_now(
        &self,
        index: &mut Index,
        output: &Output,
        step: &Step,
        count: Scalar,
        tile: ValueId,
    ) -> Result<Scalar, Refusal> {
        let ends = match output.always {
            true => Scalar::Bool(true),
            false => {
                let ends = self.finishes(index, output.tile, step);
                let runs = self.holds(index, &output.store.on, &step.now);
                index.both(ends, runs)
            }
        };
        let stores = self.on_last_visit(index, ends, output, &step.now);
        index.when(stores, |index| self.store(index, output, tile, &step.now))?;
        if output.always {
            return Ok(index.number(Add, count, Scalar::Int(1)));
        }
        let ends = self.counts(index, output, step);
        Ok(index.count_if(ends, count))
    }

    /// Stores the tile the step before finished.
    fn store_before(
        &self,
        index: &mut Index,
        output: &Output,
        step: &Step,
        count: Scalar,
    ) -> Result<Scalar, Refusal> {
        let written = index.number(Sub, count, Scalar::Int(1));
        let slot = self.slot_of(index, output, written);
        let mut ended = index.number(GreaterOrEqual, step.number, Scalar::Int(1));
        let next = match output.always {
            true => index.number(Add, count, Scalar::Int(1)),
            false => {
                let changes = self.changes(index, output.tile, &step.before, &step.now);
                // The log has the store of a tile that never changes too, though
                // no step takes it.
                ended = index.number(And, ended, changes);
                let runs = self.holds(index, &output.store.on, &step.before);
                ended = index.both(ended, runs);
                let ends = self.counts(index, output, step);
                index.count_if(ends, count)
            }
        };
        let stores = self.on_last_visit(index, ended, output, &step.before);
        index.when(stores, |index| {
            let tile = self.stored_tile(index, output, slot, &step.before)?;
            self.store(index, output, tile, &step.before)
        })?;
        Ok(next)
    }

    /// Stores behind the loop what its last step finished.
    fn last_stores(&self, index: &mut Index, ended: &[Scalar]) -> Result<(), Refusal> {
        let plan = self.plan();
        if plan.store_lag == 0 || self.outputs.is_empty() {
            return Ok(());
        }
        let step = index.number(Sub, ended[0], Scalar::Int(1));
        let at = index.unravel(step, &self.lengths);
        let mut last = [0; plan::MAX_RANK];
        for (index, steps) in last.iter_mut().zip(&self.lengths) {
            *index = steps - 1;
        }
        for (output, &count) in self.outputs.iter().zip(&ended[1..]) {
            if plan.runs(&output.store.on, &last) {
                let written = index.number(Sub, count, Scalar::Int(1));
                let slot = self.slot_of(index, output, written);
                let tile = self.stored_tile(index, output, slot, &at)?;
                self.store(index, output, tile, &at)?;
            }
        }
        Ok(())
    }
}

/// The tiles in use on a step, by buffer, and those the outputs are stored from.
struct Slots {
    tiles: Vec<ValueId>,
    stored: Vec<ValueId>,
}

fn tiles_read(pass: &plan::Pass) -> impl Iterator<Item = BufferId> + '_ {
    pass.reads.iter().filter_map(|read| match read.held {
        Held::Tile(buffer, _) => Some(buffer),
        Held::Input(_) => None,
    })
}

/// The passes.
impl Nest<'_> {
    /// Writes a pass: one dispatch of its ops, and the views beside it.
    fn pass(
        &self,
        index: &mut Index,
        pass: &plan::Pass,
        tiles: &[ValueId],
        at: &Indices,
    ) -> Result<(), Refusal> {
        let mut reads = vec![];
        for read in &pass.reads {
            reads.push(match &read.held {
                Held::Input(input) => self.given(*input)?,
                Held::Tile(buffer, None) => tiles[*buffer],
                Held::Tile(buffer, Some(part)) => self.part(index, tiles[*buffer], part, at)?,
            });
        }
        let mut ops: Vec<OpId> = vec![];
        for op in &pass.ops {
            let made = self.add_op(index, pass, op, &reads, &ops)?;
            ops.push(made);
        }
        let written = pass.writes.iter().map(|write| match write.what {
            Operand::Made { op, result } => {
                Ok(index.program[ops[usize::from(op)]].results[usize::from(result)])
            }
            _ => Err(Refusal::invalid("a pass writes what it does not compute")),
        });
        let written = written.collect::<Result<_, _>>()?;
        let written = self.dispatch(index, pass, ops, written, tiles);
        for (write, value) in pass.writes.iter().zip(written) {
            let mut into = tiles[write.into];
            if let Some(part) = &write.part {
                into = self.part(index, into, part, at)?;
            }
            let shape = index.program.shape(value).to_vec();
            if index.program.shape(into) != shape {
                into = index.view(into, &shape)?;
            }
            index.insert(value, into)?;
        }
        Ok(())
    }

    /// Adds what an op of a pass computes, in no body yet.
    fn add_op(
        &self,
        index: &mut Index,
        pass: &plan::Pass,
        op: &PassOp,
        reads: &[ValueId],
        before: &[OpId],
    ) -> Result<OpId, Refusal> {
        let kernel = &self.planned.program;
        let named = |operand: &Operand| match *operand {
            Operand::None => Arg::None,
            Operand::Read(read) => Arg::Value(reads[usize::from(read)]),
            Operand::Made { op, result } => {
                Arg::Value(index.program[before[usize::from(op)]].results[usize::from(result)])
            }
        };
        let mut args = arguments(kernel, op, named);
        let mut target = target(kernel, op);
        if target == "aten.view.default" {
            // A tile a dim of which is repeated has no other view of its memory.
            target = "aten.reshape.default";
            let shape = args.get("size").clone();
            args = Args::positional([("self", args.get("self").clone()), ("shape", shape)]);
        }
        let kind = index.program.read_kind(target, &args)?;
        let own = op.what.op().map(|id| &kernel[id]);
        let mut made = vec![];
        match computed(kernel, op).map(|id| &kernel[id]) {
            _ if kind == OpKind::ReadNumber => made.push(number("item", false)),
            Some(op_of) if op_of.results.len() > 1 => {
                for (nth, &result) in op_of.results.iter().enumerate() {
                    let value = &kernel.values[result];
                    let shape = match op.what {
                        TileOp::Pack(_) => self.filled(pass, before.len(), nth),
                        _ => shared_out(kernel, op_of, value, &op.sizes)?,
                    };
                    made.push(tile_value(value, shape));
                }
            }
            _ => {
                let part = own.and_then(|own| own.results.first());
                let like = match op.makes.or(part.copied()) {
                    Some(value) => &kernel.values[value],
                    None => {
                        let first = args.values().next().map(|(_, v)| v);
                        let first = first.ok_or_else(|| Refusal::invalid("an op reads nothing"))?;
                        &index.program.values[first]
                    }
                };
                let mut value = tile_value(like, op.sizes.to_vec());
                if computed(kernel, op).or(op.what.op()).is_none() {
                    // No op of the kernel tells how it is stored.
                    value.stored_as = value.computed_as;
                }
                let widest = widest(index.program, args.values().map(|(_, v)| v));
                let floats = |dtype: &Dtype| dtype.is_float() && value.computed_as.is_float();
                let told = kind == OpKind::Cast || kind.is_product();
                if let Some(widest) = widest.filter(floats).filter(|_| !told) {
                    // The pass may have left out a cast ahead of the op.
                    if value.stored_as == value.computed_as {
                        value.stored_as = widest;
                    }
                    value.computed_as = widest;
                }
                if let Some((_, first)) = args.values().next().filter(|_| shows(&kind)) {
                    value.stored_as = index.program.values[first].stored_as;
                }
                made.push(value);
            }
        }
        let float_cast = kind == OpKind::Cast && {
            let from = args.values().next();
            let from = from.map_or(made[0].computed_as, |(_, v)| {
                index.program.values[v].computed_as
            });
            let to = made[0].computed_as;
            from != to && from.is_float() && to.is_float()
        };
        let id = index.add(kind, target, args, made);
        let op = &mut index.program[id];
        op.float_cast = float_cast;
        if let Some(own) = own {
            op.name.clone_from(&own.name);
        }
        Ok(id)
    }

    /// The sizes of the tile that a result of the op at this place fills.
    fn filled(&self, pass: &plan::Pass, op: usize, result: usize) -> Vec<i64> {
        let mut writes = pass.writes.iter();
        let fills = |write: &&plan::Write| match write.what {
            Operand::Made {
                op: by,
                result: nth,
            } => (by.into(), nth.into()) == (op, result),
            _ => false,
        };
        let tile = writes.find(fills).map(|write| write.into);
        tile.map_or(vec![], |id| sizes(&self.plan().buffers[id].tile))
    }

    /// Puts the ops of a pass into the open body: those that compute as one
    /// dispatch, the others beside it. Returns by what values the body knows
    /// `written`.
    fn dispatch(
        &self,
        index: &mut Index,
        pass: &plan::Pass,
        ops: Vec<OpId>,
        written: Vec<ValueId>,
        tiles: &[ValueId],
    ) -> Vec<ValueId> {
        let within = within(index.program, pass, &ops);
        let beside = ops.into_iter().filter(|op| !within.contains(op));
        let (before, after): (Vec<_>, Vec<_>) =
            beside.partition(|&op| within.first().is_none_or(|&first| op < first));
        let mut known = Known::new();
        for op in before {
            put_alone(index, op, &written, &mut known);
        }
        let is_known = match within[..] {
            [op] if pass.regions().next().is_none() => {
                index.program[op]
                    .args
                    .rename(|v| *known.get(&v).unwrap_or(&v));
                know_as_before(index, op, &written, &mut known)
            }
            _ => within.is_empty(),
        };
        if !is_known {
            let behind = after.iter().flat_map(|&op| index.program[op].operands());
            let read: Vec<_> = behind.chain(written.iter().copied()).collect();
            self.put_together(index, pass, within, &read, tiles, &mut known);
        }
        for op in after {
            put_alone(index, op, &written, &mut known);
        }
        written
            .into_iter()
            .map(|v| *known.get(&v).unwrap_or(&v))
            .collect()
    }

    /// Puts ops into the open body as one dispatch, which gives those of their
    /// results that `read` names.
    fn put_together(
        &self,
        index: &mut Index,
        pass: &plan::Pass,
        ops: Vec<OpId>,
        read: &[ValueId],
        tiles: &[ValueId],
        known: &mut Known,
    ) {
        let regions: Vec<_> = pass.regions().collect();
        let mut results: Vec<ValueId> = vec![];
        for &id in &ops {
            let op = &mut index.program[id];
            op.args.rename(|v| *known.get(&v).unwrap_or(&v));
            let shown = op.operands().next().filter(|v| !read.contains(v));
            let place = results.iter().position(|&v| Some(v) == shown);
            if let Some(place) = place.filter(|_| index.program.is_alias(id)) {
                // One of several results that only this view reads: the
                // dispatch gives the view in its place.
                results[place] = index.program[id].results[0];
            } else if index.program[id].results.iter().any(|v| read.contains(v)) {
                results.extend(&index.program[id].results);
            }
            // A fused group names tiles without their memory.
            if !regions.is_empty() && index.program.is_alias(id) {
                lies_in_source(index.program, id);
            }
        }
        let mut work = ops.iter().filter(|&&op| !index.program.is_alias(op));
        let name = match (work.next(), work.next()) {
            (Some(&op), other) if other.is_none() || !regions.is_empty() => {
                index.program[op].name.clone()
            }
            _ => "fused".to_owned(),
        };
        let made = results.iter().map(|&v| index.program.values[v].clone());
        let made = made.collect();
        let given = results.iter().map(|&v| Arg::Value(v)).collect();
        let kernel_ops = pass.ops.iter().filter_map(|op| op.what.op());
        let mut kinds = kernel_ops.map(|id| &self.planned.program[id].kind);
        let holds_product = kinds.any(OpKind::is_product);
        let slots = self.plan().buffers.iter().map(|buffer| buffer.slots);
        let scratch = regions.iter();
        let kind = OpKind::Pass(Box::new(Pass {
            name,
            body: index.add_body(ops, vec![], given),
            units: pass.units,
            price: pass.price,
            cut: holds_product.then(|| cut(self.plan(), &self.planned.axes)),
            slots: slots.max().filter(|_| holds_product).unwrap_or(1),
            scratch: scratch
                .map(|&(table, buffer)| (table.name().to_owned(), tiles[buffer]))
                .collect(),
        }));
        let dispatch = index.add(kind, "pass", Args::default(), made);
        index.put(dispatch);
        // What the dispatch gives is another value than what its op makes.
        known.extend(
            results
                .into_iter()
                .zip(index.program[dispatch].results.iter().copied()),
        );
    }
}

/// How a unit runs a tile cut along these axes.
pub fn cut(plan: &Plan, axes: &[usize]) -> Cut {
    match &plan.mapping {
        Some(mapping) => Cut::Mapped {
            orders: mapping.orders.to_vec(),
            blocks: mapping.blocks.to_vec(),
        },
        None => Cut::Grid {
            tile: axes.iter().map(|&axis| plan.tile[axis]).collect(),
            grid: axes
                .iter()
                .map(|&axis| plan.count(plan.loops_of(axis)))
                .collect(),
        },
    }
}

/// By what other value the body around a pass knows one of its ops' results.
type Known = HashMap<ValueId, ValueId>;

/// The ops of a pass that a unit runs. Two or more take the views among them
/// along, but for those behind an op of several results and a last clone.
fn within(program: &Program, pass: &plan::Pass, ops: &[OpId]) -> Vec<OpId> {
    if pass.regions().next().is_some() {
        return ops.to_vec();
    }
    if pass.units == Units::default() {
        return vec![];
    }
    // The CPU works on single elements.
    let alone = |op| program[op].kind == OpKind::ReadNumber || program.is_scalar_work(op);
    let runs = |op| !program.is_alias(op) && !alone(op);
    if ops.iter().filter(|&&op| runs(op)).count() < 2 {
        return ops.iter().copied().filter(|&op| runs(op)).collect();
    }
    let mut behind: Vec<OpId> = vec![];
    for &op in ops.iter().filter(|&&op| program.is_alias(op)) {
        let maker = program[op].operands().next().and_then(|v| program.maker(v));
        let maker = maker.filter(|maker| ops.contains(maker));
        if maker.is_some_and(|m| program[m].results.len() > 1 || behind.contains(&m)) {
            behind.push(op);
        }
    }
    let read = |v: ValueId| ops.iter().any(|&op| program[op].operands().any(|r| r == v));
    let ends_in_clone = |op: OpId| {
        let is_clone = matches!(program[op].kind, OpKind::Clone { .. });
        is_clone && !read(program[op].results[0])
    };
    ops.iter()
        .copied()
        .filter(|&op| !behind.contains(&op) && !ends_in_clone(op))
        .collect()
}

/// Tells that a view has the memory of what it views.
fn lies_in_source(program: &mut Program, view: OpId) {
    let source = program[view].operands().next();
    if let Some(source) = source {
        let result = program[view].results[0];
        program.values[result].memory = program.values[source].memory;
    }
}

/// Takes the results of an equal op of the open body for those of an op, if
/// there is one. An op writes into one buffer, so not if both are stored.
fn know_as_before(index: &mut Index, op: OpId, written: &[ValueId], known: &mut Known) -> bool {
    let Some(same) = index.same_work(op) else {
        return false;
    };
    let results = &index.program[op].results;
    let before = &index.program[same].results;
    if results.iter().any(|v| written.contains(v)) && before.iter().any(|&v| index.is_stored(v)) {
        return false;
    }
    known.extend(results.iter().copied().zip(before.iter().copied()));
    true
}

/// Puts a view into the open body, or an op as work of the CPU.
fn put_alone(index: &mut Index, op: OpId, written: &[ValueId], known: &mut Known) {
    let program = &mut *index.program;
    program[op].args.rename(|v| *known.get(&v).unwrap_or(&v));
    if !program.is_alias(op) {
        if know_as_before(index, op, written, known) {
            return;
        }
        let program = &mut *index.program;
        if program[op].kind != OpKind::ReadNumber {
            let computes = program[op].kind.computes();
            program[op].kind = OpKind::Host { computes };
        }
        return index.put(op);
    }
    lies_in_source(program, op);
    index.put(op);
}

/// Whether an op gives elements of what it reads as they are.
fn shows(kind: &OpKind) -> bool {
    !kind.computes() && *kind != OpKind::Cast
}

/// The widest dtype among some tensors.
fn widest(program: &Program, tensors: impl Iterator<Item = ValueId>) -> Option<Dtype> {
    let tensors = tensors.map(|v| &program.values[v]);
    let dtypes = tensors.filter(|t| !t.shape.is_empty());
    dtypes
        .map(|t| t.computed_as)
        .min_by_key(|dtype| std::cmp::Reverse(dtype.bits))
}

/// How a buffer is stored: a view written there as what it shows, which the
/// kernel may not tell of the view itself.
fn stored_as(planned: &Planned, id: BufferId) -> Dtype {
    let Planned { program, plan, .. } = planned;
    let buffer = &plan.buffers[id];
    if buffer.stored_as != buffer.computed_as {
        return buffer.stored_as;
    }
    let mut writes = plan.passes.iter().flat_map(|pass| {
        let writes = pass.writes.iter().filter(|write| write.into == id);
        writes.filter_map(|write| match write.what {
            Operand::Made { op, .. } => pass.ops[usize::from(op)].what.op(),
            _ => None,
        })
    });
    let mut op = writes.next();
    let mut dtype = buffer.stored_as;
    while let Some(view) = op.filter(|&op| shows(&program[op].kind)) {
        let Some(source) = program[view].operands().next() else {
            break;
        };
        dtype = program.values[source].stored_as;
        op = program.maker(source);
    }
    dtype
}

/// A value of a pass, which has no memory until it is written.
fn tile_value(like: &Value, shape: Vec<i64>) -> Value {
    Value {
        shape,
        memory: Memory::Unplaced,
        ..like.clone()
    }
}

/// The sizes of one of several results on a tile: it has the share of the tile
/// that the whole result has of what the op reads, such as a scale per block.
fn shared_out(kernel: &Program, op: &Op, result: &Value, tile: &Dims) -> Result<Vec<i64>, Refusal> {
    let source = op.operands().next().map_or(&[][..], |v| kernel.shape(v));
    if source.len() != tile.len() || result.shape.len() != tile.len() {
        return Err(Refusal::unbuilt(format!(
            "{}: a result of another rank than what the op reads is not built",
            op.name
        )));
    }
    let dims = tile.iter().zip(source.iter().zip(&result.shape));
    Ok(dims.map(|(&n, (&from, &to))| ceil(n * to, from)).collect())
}
