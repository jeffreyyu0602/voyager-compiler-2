//! What a plan costs: the DRAM bytes it moves and the cycles it takes, on a
//! timeline of its copies and passes. A pass is priced by the requests it
//! sends to the scratchpad's banks.
pub mod attention;
mod bandwidth;
mod ends;
mod matrix_op;
mod overlap;
mod placement;
mod timing;
mod traffic;
mod vector;
mod waits;

use crate::backend::voyager::hardware::{
    ceil, gcd, host_rate, Hardware, MVM_BUFFERED_BLOCKS, REDUCER_ROUND_CYCLES, VECTOR_LAUNCH_CYCLES,
};
use crate::codegen::ir::module::{Module, OpId};
use crate::codegen::ir::{ops, views};
use crate::codegen::plan::*;
use ends::Ends;
pub use matrix_op::{matrix_op_place, read_of};
use matrix_op::{MatrixOpTile, Unit};
pub use placement::Solved;
use std::cell::OnceCell;
use std::ops::Range;
use timing::Schedule;
pub use traffic::{Copied, Traffic};
pub use vector::is_worth_a_second_trip;
use vector::Launch;

/// What the price needs of a tile's plan again and again, whatever slots its
/// buffers get.
pub struct Layout {
    /// The bytes one slot of each buffer takes.
    sizes: Vec<i64>,
    /// How far reads go past the end of each buffer.
    tails: Vec<i64>,
    /// By pass.
    works: Vec<Work>,
    matrix_op: Option<MatrixOpTile>,
    /// The buffers that share banks, None without banks.
    groups: Vec<Vec<BufferId>>,
    /// Counted once the first price or shared bank needs them.
    beside: OnceCell<Beside>,
    /// The place of the tile among those that asked for banks. Of the array its
    /// phases before its block order is chosen decide what shares banks.
    asked: OnceCell<usize>,
}

/// What the price needs of one pass.
struct Work {
    launch: Launch,
    /// It holds a matmul or conv, on whatever unit.
    matrix_op: bool,
    /// The reads that op takes, one bit each, and those of them that count as streams of the
    /// ops behind too.
    matrix_op_reads: u32,
    shared_reads: u32,
    /// The reads that the ops behind it take, one bit each: also some of its own.
    reads_behind: u32,
    /// Ops of its own behind the first.
    follows: bool,
    /// Its end shows on the counter of the matrix units.
    ends_on_matrix: bool,
    /// The cycles of a pass the host runs, by op.
    host: Option<Vec<i64>>,
    /// Where its result goes: of a block quantize, the codes.
    output: BufferId,
    /// The scales of a block quantize.
    scale: Option<BufferId>,
    /// The arrays of the outliers it takes out.
    entries: Few<BufferId, 3>,
}

/// What one part of a pass, streamed at one rate, asks of the banks.
pub struct Phase {
    base: f64,
    floor: f64,
    runs: i64,
    /// Requests to each buffer.
    words: Vec<f64>,
}

/// What the prices of a plan share while its slots stay the same.
#[derive(Default)]
pub struct Timed {
    schedule: Option<Schedule>,
    /// The prices timed last and the cycles they take at least.
    last: (i64, Vec<Price>),
}

/// The phases of the passes beside the array, which no mapping changes.
struct Beside {
    list: Vec<Phase>,
    /// None for a round of the array.
    of_pass: Vec<Option<Range<usize>>>,
}

/// The phases of all passes.
#[derive(Clone, Copy)]
struct Phases<'a> {
    beside: &'a Beside,
    /// Those of a matrix op on the array under one mapping, which stand for all
    /// its rounds: the fill of its buffers, a block, the stream behind it.
    array: Option<&'a [Phase; 3]>,
}

/// The array's cycles on one tile.
struct ArrayPrice {
    blocks: f64,
    steady: f64,
    riding: Option<f64>,
}

impl Work {
    fn of(plan: &Plan, module: &Module, pass: &Pass) -> Self {
        let matrix_op = matrix_op::matrix_op_place(module, pass);
        let mut matrix_op_reads = 0;
        let mut shared_reads = 0;
        let decoded =
            matrix_op.filter(|_| pass.units.matrix_op == Some(MatrixOpUnit::MatrixVector));
        for operand in pass.ops[..decoded.unwrap_or(0)]
            .iter()
            .flat_map(|op| op.operands.iter())
        {
            // The scales its fetch decodes an operand with.
            if let Operand::Read(read) = operand {
                matrix_op_reads |= 1 << read;
            }
        }
        let named = matrix_op.and_then(|at| Some((at, pass.ops[at].what.op()?)));
        if let Some((at, op)) = named {
            let has_window = matches!(module.taps(op), Ok(Some(_)));
            let is_array = pass.units.matrix_op == Some(MatrixOpUnit::Array);
            let names = module[op].named_values().into_iter().map(|(name, _)| name);
            for (name, &operand) in names.zip(pass.ops[at].operands.iter()) {
                let read = matrix_op::read_of(pass, operand).map_or(0, |read| 1 << read);
                matrix_op_reads |= read;
                // The array reads its weight, and the image of a conv, while they write: only
                // so does the placement see that these meet.
                let is_held = name.starts_with("weight") || has_window && name.starts_with("input");
                if matches!(operand, Operand::Made { .. }) || is_array && is_held {
                    shared_reads |= read;
                }
            }
        }
        let behind = pass.ops.iter().skip(matrix_op.map_or(0, |at| at + 1));
        let reads_behind = behind
            .filter(|op| !renames(module, &op.what))
            .flat_map(|op| op.operands.iter())
            .filter_map(|&operand| read_as_it_lies(module, pass, operand))
            .fold(0, |all, read| all | 1 << read);
        let mut work = Self {
            launch: Launch::of(module, plan, pass),
            matrix_op: matrix_op.is_some(),
            matrix_op_reads,
            shared_reads,
            reads_behind,
            follows: false,
            ends_on_matrix: false,
            host: None,
            output: pass.writes.first().map_or(0, |write| write.into),
            scale: None,
            entries: Few::default(),
        };
        let mut works = pass.ops.iter().enumerate();
        let last = works.rfind(|(_, op)| !renames(module, &op.what));
        let last = last.map(|(at, _)| at);
        work.follows = matrix_op.is_some() && last != matrix_op;
        // The vector unit always finishes what the sparse unit adds to.
        work.ends_on_matrix =
            pass.units.matrix_op.is_some() && !pass.units.sparse && last == matrix_op;

        for write in &pass.writes {
            match quantized_part(module, pass, write.what) {
                Some(QuantizedPart::Codes) => work.output = write.into,
                Some(QuantizedPart::Scale) => work.scale = Some(write.into),
                // A quantize has three such results, which the list holds.
                Some(QuantizedPart::Entries) => {
                    let _ = work.entries.push(write.into);
                }
                None => {}
            }
        }
        if pass.units == Units::default() {
            let write = pass.writes.first();
            let elements = write.map_or(0, |write| {
                traffic::elements(&plan.buffers[write.into], write.part.as_ref())
            });
            let rate = |op: &PassOp| match op.what {
                // An expand that repeats is work, also for a tile of one element.
                TileOp::Resize(id, _) if module[id].target == ops::EXPAND => host_rate(""),
                what if renames(module, &what) => 0,
                TileOp::Op(id) => host_rate(module[id].target.symbol()),
                _ => host_rate(""),
            };
            let cycles = pass.ops.iter().map(|op| elements * rate(op));
            work.host = Some(cycles.collect());
        }
        work
    }

    /// The cycles of a pass the host runs.
    fn host_cycles(&self) -> Option<i64> {
        self.host.as_ref().map(|cycles| cycles.iter().sum())
    }
}

/// An op of a pass that only names a tile anew.
fn renames(module: &Module, what: &TileOp) -> bool {
    match what {
        TileOp::View(_) | TileOp::Resize(..) | TileOp::Dense(_) => true,
        TileOp::Op(id) => views::is_view(module[*id].target),
        _ => false,
    }
}

/// The read that an operand is, under whatever name; None for a value that an op of the
/// pass computes.
fn read_as_it_lies(module: &Module, pass: &Pass, mut operand: Operand) -> Option<u8> {
    loop {
        match operand {
            Operand::Read(read) => return Some(read),
            Operand::Made { op, .. } => {
                let op = &pass.ops[usize::from(op)];
                if !renames(module, &op.what) {
                    return None;
                }
                operand = *op.operands.first()?;
            }
            Operand::None => return None,
        }
    }
}

fn is_block_quantize(module: &Module, op: OpId) -> bool {
    [ops::QUANTIZE_MX, ops::QUANTIZE_MX_OUTLIER].contains(&module[op].target)
}

enum QuantizedPart {
    Entries,
    Scale,
    Codes,
}

/// Which result of a block quantize an operand is, under whatever name.
fn quantized_part(module: &Module, pass: &Pass, mut what: Operand) -> Option<QuantizedPart> {
    loop {
        let Operand::Made { op, result } = what else {
            return None;
        };
        let op = &pass.ops[usize::from(op)];
        if renames(module, &op.what) {
            what = *op.operands.first()?;
            continue;
        }
        let (TileOp::Op(id) | TileOp::Pack(id)) = op.what else {
            return None;
        };
        if !is_block_quantize(module, id) {
            return None;
        }
        let has_outliers = module[id].target == ops::QUANTIZE_MX_OUTLIER;
        return Some(match (has_outliers, result) {
            (false, 0) | (true, 3) => QuantizedPart::Scale,
            (false, _) | (true, 4) => QuantizedPart::Codes,
            (true, _) => QuantizedPart::Entries,
        });
    }
}

/// The tiles a pass reads besides its matrix op's operands.
fn reads_beside<'a>(pass: &'a Pass, work: &Work) -> impl Iterator<Item = (BufferId, &'a Read)> {
    let taken = work.matrix_op_reads;
    let reads = pass.reads.iter().enumerate();
    reads
        .filter(move |(i, _)| taken >> i & 1 == 0)
        .filter_map(|(_, read)| match read.held {
            Held::Tile(buffer, _) => Some((buffer, read)),
            Held::Input(_) => None,
        })
}

/// The kernel inputs that the ops behind a matrix op on the array count as their
/// streams: those they read, the weight, a conv's image, and an operand the array takes
/// through a view.
fn streams_beside<'a>(
    plan: &'a Plan,
    pass: &'a Pass,
    work: &Work,
) -> impl Iterator<Item = BufferId> + 'a {
    let taken = work.matrix_op_reads & !work.shared_reads;
    let pointers = plan.sparse.map(|sparse| sparse.pointers);
    let reads = pass.reads.iter().enumerate();
    reads.filter_map(move |(i, read)| match &read.held {
        Held::Tile(buffer, _) if taken >> i & 1 == 0 && Some(*buffer) != pointers => {
            is_loaded(&plan.buffers[*buffer]).then_some(*buffer)
        }
        _ => None,
    })
}

/// Whether a result is stored straight from this tile. One stored in parts,
/// such as a row padded to whole lanes, is a scratch tile.
fn is_result(buffer: &Buffer) -> bool {
    buffer.store.is_some()
}
fn is_loaded(buffer: &Buffer) -> bool {
    buffer.load.is_some()
}
/// Whether a tile has several elements along an axis, and other ones when the
/// axis moves.
fn follows(plan: &Plan, buffer: &Buffer, axis: usize) -> bool {
    let along = |dim: &Dim| dim.loops.iter().any(|p| plan.loops[p].axis == axis);
    let mut dims = buffer.tile.iter();
    dims.any(|dim| !dim.stretched && along(dim))
}

fn record_writes(bits: i64, word: i64) -> f64 {
    let bytes = ceil(bits, 8);
    let period = word / gcd(bytes, word);
    (ceil(bytes, word) * (2 * period - 1)) as f64 / period as f64
}

impl Phase {
    fn new(base: i64, runs: i64, words: Vec<f64>) -> Self {
        Self {
            base: base as f64,
            floor: words.iter().copied().fold(base as f64, f64::max),
            runs,
            words,
        }
    }
}

impl Beside {
    fn of(plan: &Plan, layout: &Layout, h: &Hardware) -> Self {
        let mut list = Vec::with_capacity(plan.passes.len());
        let mut of_pass = vec![Some(0..0); plan.passes.len()];
        for &id in &plan.order {
            let work = &layout.works[id];
            let start = list.len();
            match layout.matrix_op.as_ref().filter(|_| work.matrix_op) {
                Some(matrix_op) => match matrix_op.unit {
                    Unit::Array => {
                        of_pass[id] = None;
                        continue;
                    }
                    Unit::Image => list.push(matrix_op::image(plan, id, matrix_op, h)),
                    Unit::MatrixVector => {
                        list.push(matrix_op::dot(plan, id, matrix_op, h));
                        // The placement considers only the GEMMs of the vector unit. The
                        // stream behind them still takes its time.
                        let stream = vector::stream(plan, layout, id, matrix_op, h);
                        list.push(Phase { runs: 0, ..stream });
                    }
                },
                None if plan.passes[id].units.vector => {
                    vector::vector_phases(plan, layout, id, h, &mut list);
                }
                None => {}
            }
            of_pass[id] = Some(start..list.len());
        }
        Self { list, of_pass }
    }
}

impl<'a> Phases<'a> {
    /// Of a round of the array its block.
    fn of_pass(self, pass: PassId) -> &'a [Phase] {
        match (&self.beside.of_pass[pass], self.array) {
            (Some(own), _) => &self.beside.list[own.clone()],
            (None, Some(array)) => &array[1..2],
            (None, None) => &[],
        }
    }
}

/// One slot per allocated buffer. A group may span several banks, and
/// independent streams can share the part of a bank where their slots meet.
fn peaks(phase: &Phase, plan: &Plan, layout: &Layout, bank: i64) -> [f64; 2] {
    // Average the two slot layouts. Shallow members stay in region zero
    // when their double-buffered neighbours advance to the second region.
    let mut first = phase.floor;
    let mut second = phase.floor;
    let shared = |group: &&Vec<BufferId>| group.len() > 1 || phase.words[group[0]] > phase.floor;
    for group in layout.groups.iter().filter(shared) {
        let mut offset = 0;
        let mut loads = [0.; 2];
        for &i in group {
            let size = layout.sizes[i];
            let mut left = size;
            while left > 0 {
                let bytes = left.min(bank - offset);
                let region = (plan.buffers[i].slots - 1) as usize;
                loads[region] += phase.words[i] * (bytes as f64 / size as f64);
                first = first.max(loads[0] + loads[1]);
                second = second.max(loads[0]).max(loads[1]);
                offset += bytes;
                left -= bytes;
                if offset == bank {
                    offset = 0;
                    loads = [0.; 2]
                }
            }
        }
    }
    [first, second]
}

/// How many tiles a pass reads or writes at an address that the CPU computes on each step.
fn moving(plan: &Plan, pass: &Pass) -> i64 {
    let reads = pass.reads.iter().filter_map(|read| match &read.held {
        Held::Tile(buffer, part) => Some((*buffer, part.as_ref())),
        Held::Input(_) => None,
    });
    let writes = pass
        .writes
        .iter()
        .map(|write| (write.into, write.part.as_ref()));
    let moves = |(buffer, part): &(BufferId, Option<&Window>)| {
        let mut starts = part.iter().flat_map(|part| part.start.iter());
        plan.buffers[*buffer].slots > 1 || starts.any(|start| start.moves.is_some())
    };
    reads.chain(writes).filter(moves).count() as i64
}

/// The cycles the busiest of the array, the vector unit and the host works.
fn busiest(plan: &Plan, works: &[Work], prices: &[Price]) -> i64 {
    let [mut array, mut vector, mut host] = [0; 3];
    for (pass, (work, price)) in plan.passes.iter().zip(works.iter().zip(prices)) {
        let engine = match (work.host_cycles(), pass.units.matrix_op) {
            (Some(_), _) => &mut host,
            (_, Some(_)) => &mut array,
            _ => &mut vector,
        };
        *engine += plan.times(&pass.on) * work.host_cycles().unwrap_or(price.span);
    }
    array.max(vector).max(host)
}

impl Layout {
    pub fn new(plan: &Plan, module: &Module, h: &Hardware) -> Self {
        let size = |buffer: &Buffer| h.allocation(buffer.room(), i64::from(buffer.stored_as.bits));
        let sizes: Vec<_> = plan.buffers.iter().map(size).collect();
        let works: Vec<_> = plan
            .passes
            .iter()
            .map(|pass| Work::of(plan, module, pass))
            .collect();
        let rounds = plan.order.iter().copied().filter(|&id| works[id].matrix_op);
        Self {
            tails: placement::read_tails(plan, h, &sizes),
            matrix_op: MatrixOpTile::of(plan, module, &rounds.collect::<Vec<_>>()),
            sizes,
            works,
            groups: vec![],
            beside: OnceCell::new(),
            asked: OnceCell::new(),
        }
    }

    fn beside(&self, plan: &Plan, h: &Hardware) -> &Beside {
        self.beside.get_or_init(|| Beside::of(plan, self, h))
    }

    /// The fewest cycles the array works, as far as they are quickly known.
    pub fn least(&self, plan: &Plan, h: &Hardware) -> i64 {
        let matrix_op = self.matrix_op.as_ref().filter(|p| p.unit == Unit::Array);
        matrix_op.map_or(0, |matrix_op| matrix_op.least(plan, h))
    }

    /// What the array asks of the banks under the mapping the layout has.
    pub fn array_phases(&self, plan: &Plan, h: &Hardware) -> Option<[Phase; 3]> {
        let matrix_op = self.matrix_op.as_ref().filter(|p| p.unit == Unit::Array)?;
        Some(matrix_op::matrix_phases(plan, self, matrix_op, h, false))
    }

    /// Takes another mapping of the array's loops for the matrix op.
    pub fn map(&mut self, mapping: &Mapping) {
        let Some(matrix_op) = &mut self.matrix_op else {
            return;
        };
        // The order of the blocks does not decide what shares banks.
        if matrix_op.map(mapping) {
            self.asked.take();
        }
    }

    /// The bytes of one slot of a buffer.
    pub fn size(&self, buffer: BufferId) -> i64 {
        self.sizes[buffer]
    }

    /// How many bytes are too many for the slots that the buffers have now; below 0 what is
    /// left.
    pub fn lacks(&self, plan: &Plan, h: &Hardware) -> i64 {
        let slots = plan.buffers.iter().map(|buffer| buffer.slots);
        placement::lacks(slots, &self.sizes, &self.tails, h)
    }

    /// Whether the buffers may fit with the slots they have now.
    pub fn may_fit(&self, plan: &Plan, h: &Hardware) -> bool {
        let slots = plan.buffers.iter().map(|buffer| buffer.slots);
        placement::may_fit(slots, &self.sizes, &self.tails, h)
    }

    /// Whether any groups of the buffers that share banks fit, for buffers that `may_fit`.
    pub fn has_groups(&self, plan: &Plan, h: &Hardware) -> bool {
        let slots = plan.buffers.iter().map(|buffer| buffer.slots);
        h.bank_bytes == 0 || placement::has_groups(slots, &self.sizes, h)
    }

    /// Gives every buffer its banks, for the slots it has now; false when they
    /// do not fit.
    pub fn place(&mut self, plan: &mut Plan, h: &Hardware, solved: &mut Solved) -> bool {
        self.groups.clear();
        let slots = plan.buffers.iter().map(|buffer| buffer.slots);
        let ask = |solved: &mut Solved| {
            let tile = || {
                let matrix_op = self.matrix_op.as_ref().filter(|p| p.unit == Unit::Array);
                let phases = |matrix_op| matrix_op::matrix_phases(plan, self, matrix_op, h, true);
                let array = matrix_op.map(phases);
                let phases = array.iter().flatten().chain(&self.beside(plan, h).list);
                solved.tile(&self.sizes, &self.tails, &phases.collect::<Vec<_>>())
            };
            *self.asked.get_or_init(tile)
        };
        let groups = placement::place(slots, &self.sizes, &self.tails, h, ask, solved);
        let Some(groups) = groups else { return false };
        for (id, group) in groups.iter().enumerate() {
            for &buffer in group {
                plan.buffers[buffer].bank_group = Some(id);
            }
        }
        self.groups = groups;
        true
    }

    /// Whether a plan can take no more cycles than the limit, before its buffers have
    /// banks: as if none shared one.
    pub fn may_win(
        &mut self,
        plan: &Plan,
        h: &Hardware,
        traffic: &Traffic,
        array: Option<&[Phase; 3]>,
        limit: i64,
    ) -> bool {
        self.groups.clear();
        let phases = Phases {
            beside: self.beside(plan, h),
            array,
        };
        let prices = self.prices(plan, h, traffic, phases, &|phase| phase.floor, limit);
        prices.is_some()
    }

    fn prices(
        &self,
        plan: &Plan,
        h: &Hardware,
        traffic: &Traffic,
        phases: Phases<'_>,
        cycles: &impl Fn(&Phase) -> f64,
        limit: i64,
    ) -> Option<(Option<ArrayPrice>, Vec<Price>)> {
        // Each engine works on one thing at a time, the DMA too.
        if traffic.cycles > limit {
            return None;
        }
        let mut array = None;
        if let (Some(matrix_op), Some(of_array)) = (&self.matrix_op, phases.array) {
            let Some(price) = self.array_price(plan, h, matrix_op, of_array, cycles, limit) else {
                return None;
            };
            array = Some(price);
        }
        let units = || plan.passes.iter().map(|pass| pass.units);
        let rides = units().any(|units| units.matrix_op.is_some() && units.vector);
        let mut prices = vec![Price::default(); plan.passes.len()];
        for (id, price) in prices.iter_mut().enumerate() {
            let units = plan.passes[id].units;
            let own = phases.of_pass(id);
            *price = match (&array, &self.matrix_op) {
                (Some((_, price)), _) if self.works[id].matrix_op => {
                    let launch = i64::from(units.vector) * VECTOR_LAUNCH_CYCLES;
                    Price {
                        riding: if rides { price.riding + launch } else { 0 },
                        ..*price
                    }
                }
                (None, Some(matrix_op))
                    if self.works[id].matrix_op && matrix_op.unit == Unit::Image =>
                {
                    self.image_price(plan, id, matrix_op, cycles(&own[0]), h)
                }
                (None, Some(matrix_op)) if units.matrix_op == Some(MatrixOpUnit::MatrixVector) => {
                    // It streams output blocks to the vector unit.
                    Price {
                        span: cycles(&own[0]).ceil() as i64 + VECTOR_LAUNCH_CYCLES,
                        riding: cycles(&own[1]).ceil() as i64,
                        steps: ceil(matrix_op.columns, h.array[0]),
                        lead_steps: MVM_BUFFERED_BLOCKS,
                        first_row_steps: 1,
                        ..Price::default()
                    }
                }
                _ => self.vector_price(id, &plan.passes[id], own.iter().map(cycles), h),
            };
            price.engine = match units.matrix_op {
                None => Engine::None,
                Some(MatrixOpUnit::Array) => Engine::Array,
                Some(MatrixOpUnit::MatrixVector) => Engine::MatrixVector,
            };
            price.vector = units.vector;
            price.moving = moving(plan, &plan.passes[id]);
        }
        if busiest(plan, &self.works, &prices) > limit {
            return None;
        }
        let ends = Ends {
            plan,
            traffic,
            works: &self.works,
            prices: &prices,
        };
        if ends.least() > limit {
            return None;
        }
        Some((array.map(|(price, _)| price), prices))
    }

    /// Prices a placed plan and writes the cost into it. False once it is known
    /// to take more cycles than the limit.
    pub fn price(
        &self,
        plan: &mut Plan,
        h: &Hardware,
        traffic: &Traffic,
        timed: &mut Timed,
        array: Option<&[Phase; 3]>,
        limit: i64,
    ) -> bool {
        let phases = Phases {
            beside: self.beside(plan, h),
            array,
        };
        let bank = h.bank_bytes;
        let cycles = |phase: &Phase| {
            let [first, second] = peaks(phase, plan, self, bank);
            (first + second) * 0.5
        };
        let known = self.prices(plan, h, traffic, phases, &cycles, limit);
        let Some((mut array, mut prices)) = known else {
            return false;
        };
        // Another order of the blocks often changes no price.
        let (least, last) = &timed.last;
        if *least > limit && *last == prices {
            return false;
        }
        let schedule = timed
            .schedule
            .get_or_insert_with(|| Schedule::new(plan, traffic, &self.works));
        let mut windows = vec![];
        let watched = overlap::possible(plan, self, phases);
        let trace = watched.then_some(&mut windows);
        let mut latency = timing::latency(plan, schedule, &prices, traffic.cycles, limit, trace);
        timed.last = (latency.min(limit.saturating_add(1)), prices.clone());
        if latency <= limit && !windows.is_empty() {
            if overlap::charge(
                plan,
                self,
                phases,
                bank,
                &windows,
                array.as_mut(),
                &mut prices,
            ) {
                latency = timing::latency(plan, schedule, &prices, traffic.cycles, limit, None);
            }
        }
        if latency > limit || latency == i64::MAX {
            return false;
        }
        for (pass, price) in plan.passes.iter_mut().zip(prices) {
            pass.price = price;
        }
        plan.cost = Cost {
            cycles: latency,
            dram_bytes: traffic.bytes,
        };
        true
    }

    /// The price all rounds of a matrix op on the array share.
    fn array_price(
        &self,
        plan: &Plan,
        h: &Hardware,
        matrix_op: &MatrixOpTile,
        phases: &[Phase; 3],
        cycles: &impl Fn(&Phase) -> f64,
        limit: i64,
    ) -> Option<(ArrayPrice, Price)> {
        let [cold, body, stream] = phases;
        let first = matrix_op.ends[0];
        let [m, n, k] = matrix_op.tile(h.array);
        let [x, c, _] = matrix_op.blocked();
        let fill = cycles(cold);
        let prices = matrix_op::block_prices(plan, self, matrix_op, body, h.bank_bytes);
        let block = (prices[0] + prices[1]) * 0.5;
        if matrix_op.array_works(fill, block, h) > limit {
            return None;
        }
        let skew = h.skew();
        let blocks = matrix_op.blocks(h.array) as f64;
        let stall = matrix_op::tail_stall(plan, self, matrix_op, h, phases, prices);
        let steady = block * blocks + stall;
        let port = h.port(matrix_op.input_bits(plan));
        let (beats, parked) = matrix_op::tail_beats(plan, self, first, Some(matrix_op), h, port);
        let ride = cycles(stream);
        let riding = (ride > 0. && !matrix_op.staged(plan, self, first)).then_some(ride);
        let drain = if parked {
            (x * c) as f64 * riding.map_or(beats as f64, |v| v / (m * n) as f64)
        } else {
            0.
        };
        let block_rows = matrix_op.rows_held(h);
        let k = k * matrix_op.taps();
        let price = Price {
            spmm: plan.sparse.is_some(),
            fill: fill.ceil() as i64,
            span: steady.ceil() as i64,
            tail: skew + drain.ceil() as i64,
            skew,
            riding: ride.ceil() as i64,
            lead_steps: ahead(block_rows * k, h),
            first_row_steps: block_rows * (k - i64::from(!parked)),
            steps: m * n * k,
            resume: resume(ride, block_rows * k, m * n * k),
            ..Price::default()
        };
        let array = ArrayPrice {
            blocks,
            steady,
            riding,
        };
        Some((array, price))
    }

    fn image_price(
        &self,
        plan: &Plan,
        pass: PassId,
        matrix_op: &MatrixOpTile,
        cycles: f64,
        h: &Hardware,
    ) -> Price {
        let [ic, oc] = h.array;
        let vector = plan.passes[pass].units.vector;
        let rows = matrix_op.rows * ceil(matrix_op.columns, oc);
        let iterations = ceil(matrix_op.summed() * matrix_op.taps(), ic);
        let block = if h.accum_rows > 0 {
            rows.min(h.accum_rows)
        } else {
            rows
        };
        let riding = if vector {
            matrix_op::riding_cycles(plan, self, pass, h, matrix_op.rows * matrix_op.columns)
        } else {
            0
        };
        let mut price = Price {
            span: cycles.ceil() as i64,
            steps: iterations * rows,
            lead_steps: ahead(block * iterations, h),
            first_row_steps: block * (iterations - 1),
            resume: resume(riding as f64, block, rows),
            riding: riding + i64::from(vector) * VECTOR_LAUNCH_CYCLES,
            ..Price::default()
        };
        if matrix_op.replicated() {
            // Replication fills the first weight tile, then pushes it
            // through the array. The last 16x16 output tile drains once.
            let port = h.port(matrix_op.input_bits(plan));
            // Wider arrays shrink the outer feature loop before the
            // two inner passes, so an odd number of passes leaves one.
            let inner = gcd(matrix_op.columns / oc, 2);
            price.fill = matrix_op.filter_fetches(plan, inner, oc, port) + ic;
            price.skew = h.skew();
            let (beats, parked) = matrix_op::tail_beats(plan, self, pass, None, h, port);
            let drain = if parked {
                price.first_row_steps += block;
                let pace = if vector {
                    riding as f64 / rows as f64
                } else {
                    beats as f64
                };
                16. * 16. * pace
            } else {
                0.
            };
            price.tail = price.skew + drain.ceil() as i64;
        }
        price
    }

    /// The launches of a vector pass one after another; nothing for the host.
    fn vector_price(
        &self,
        pass: PassId,
        run: &Pass,
        launches: impl ExactSizeIterator<Item = f64>,
        h: &Hardware,
    ) -> Price {
        let mut elapsed = 0.;
        let mut runs = Runs::default();
        for cycles in launches {
            let cycles = cycles + vector::pass_cycles(run) as f64;
            elapsed += cycles;
            // It has room for the longest op, a layer norm.
            let _ = runs.push(cycles.ceil() as i64);
        }
        // Beside a matrix op it is one run, which starts with the matrix op.
        if self.works[pass].matrix_op || runs.len() == 1 {
            runs = Runs::default();
        }
        // A bias, like a fused epilogue, sends the reduced outputs back
        // through the vector pipeline once per lane group.
        if let Some(matrix_op) = self
            .matrix_op
            .as_ref()
            .filter(|_| self.works[pass].matrix_op)
        {
            if matrix_op.biased || self.works[pass].follows {
                let groups = ceil(matrix_op.columns, h.lanes);
                elapsed += ((groups - 1) * REDUCER_ROUND_CYCLES) as f64;
            }
        }
        Price {
            span: match runs[..] {
                [] => elapsed.ceil() as i64,
                _ => runs.iter().sum(),
            },
            runs,
            ..Price::default()
        }
    }
}

/// How many steps the array is ahead when it stops: the buffers behind it are full then,
/// and there are rows on their way to them.
fn ahead(buffer: i64, h: &Hardware) -> i64 {
    buffer * (1 + i64::from(h.double_buffered)) + h.skew()
}

/// The cycles in which the vector unit reads one of these buffers.
fn resume(riding: f64, buffer: i64, steps: i64) -> i64 {
    (riding * buffer as f64 / steps.max(1) as f64).ceil() as i64
}
