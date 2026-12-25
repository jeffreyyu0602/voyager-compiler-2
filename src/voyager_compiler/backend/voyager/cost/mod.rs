//! What a plan costs: the DRAM bytes it moves and the cycles it takes, on a
//! timeline of its copies and passes. A pass is priced by the requests it
//! sends to the scratchpad's banks.
pub mod attention;
mod bandwidth;
mod overlap;
mod placement;
mod product;
mod timing;
mod traffic;
mod vector;

use crate::hardware::{ceil, gcd, host_rate, Hardware, MVM_BUFFERED_BLOCKS, VECTOR_LAUNCH_CYCLES};
use crate::plan::*;
use crate::program::{OpKind, Program};
use placement::Room;
use product::{Product, Unit};
use std::cell::OnceCell;
use std::ops::Range;
use timing::Schedule;
pub use traffic::Traffic;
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
    product: Option<Product>,
    /// The buffers that share banks, None without banks.
    groups: Vec<Vec<BufferId>>,
    /// Counted once the first price or shared bank needs them.
    beside: OnceCell<Beside>,
    /// The array's phases before its block order is chosen, which decide what
    /// shares banks.
    placing: OnceCell<[Phase; 3]>,
}

/// What the price needs of one pass.
struct Work {
    launch: Launch,
    /// It holds a matmul or conv, on whatever unit.
    product: bool,
    /// The reads that op takes, one bit each, and those it takes through a
    /// view.
    product_reads: u32,
    viewed_reads: u32,
    /// Ops of its own behind the first.
    follows: bool,
    /// Its end shows on the counter of the matrix units.
    ends_on_matrix: bool,
    /// The cycles of a pass the host runs.
    host_cycles: Option<i64>,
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
    sparse_drain: f64,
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
    /// Those of a product on the array under one mapping, which stand for all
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
    fn of(plan: &Plan, program: &Program, pass: &Pass) -> Self {
        let product = product::product_op(program, pass).map(|(at, _)| at);
        let mut product_reads = 0;
        let mut viewed_reads = 0;
        let decoded = product.filter(|_| pass.units.product == Some(ProductUnit::MatrixVector));
        for operand in pass.ops[..decoded.unwrap_or(0)]
            .iter()
            .flat_map(|op| op.operands.iter())
        {
            // The scales its fetch decodes an operand with.
            if let Operand::Read(read) = operand {
                product_reads |= 1 << read;
            }
        }
        for &operand in product.iter().flat_map(|&at| pass.ops[at].operands.iter()) {
            let read = product::read_of(pass, operand).map_or(0, |read| 1 << read);
            product_reads |= read;
            if matches!(operand, Operand::Made { .. }) {
                viewed_reads |= read;
            }
        }
        let mut work = Self {
            launch: Launch::of(program, plan, pass),
            product: product.is_some(),
            product_reads,
            viewed_reads,
            follows: false,
            ends_on_matrix: !pass.units.vector,
            host_cycles: None,
            output: pass.writes.first().map_or(0, |write| write.into),
            scale: None,
            entries: Few::default(),
        };
        let mut works = pass.ops.iter().enumerate();
        let last = works.rfind(|(_, op)| !renames(program, &op.what));
        let last = last.map(|(at, _)| at);
        work.follows = product.is_some() && last != product;
        if pass.units.product == Some(ProductUnit::MatrixVector) {
            work.ends_on_matrix = last == product;
        }

        for write in &pass.writes {
            match quantized_part(program, pass, write.what) {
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
                TileOp::Clone => 0,
                // An expand that repeats is work, also for a tile of one element.
                TileOp::Resize(id, _) if program.is_broadcast(id) => host_rate(""),
                what if renames(program, &what) => 0,
                TileOp::Op(id) => host_rate(program[id].symbol()),
                _ => host_rate(""),
            };
            work.host_cycles = Some(elements * pass.ops.iter().map(rate).sum::<i64>());
        }
        work
    }
}

/// An op of a pass that only names a tile anew.
fn renames(program: &Program, what: &TileOp) -> bool {
    match what {
        TileOp::View(_) | TileOp::Resize(..) | TileOp::Dense(_) => true,
        TileOp::Op(id) => matches!(program[*id].kind, OpKind::View | OpKind::AsStrided),
        _ => false,
    }
}

enum QuantizedPart {
    Entries,
    Scale,
    Codes,
}

/// Which result of a block quantize an operand is, under whatever name.
fn quantized_part(program: &Program, pass: &Pass, mut what: Operand) -> Option<QuantizedPart> {
    loop {
        let Operand::Made { op, result } = what else {
            return None;
        };
        let op = &pass.ops[usize::from(op)];
        if renames(program, &op.what) {
            what = *op.operands.first()?;
            continue;
        }
        let (TileOp::Op(id) | TileOp::Pack(id)) = op.what else {
            return None;
        };
        let OpKind::BlockQuantize { outliers, .. } = &program[id].kind else {
            return None;
        };
        return Some(match (outliers.is_some(), result) {
            (false, 0) | (true, 3) => QuantizedPart::Scale,
            (false, _) | (true, 4) => QuantizedPart::Codes,
            (true, _) => QuantizedPart::Entries,
        });
    }
}

/// The tiles a pass reads besides its product's operands.
fn reads_beside<'a>(
    pass: &'a Pass,
    work: &Work,
) -> impl Iterator<Item = (BufferId, Option<&'a Window>)> {
    let taken = work.product_reads;
    let reads = pass.reads.iter().enumerate();
    reads
        .filter(move |(i, _)| taken >> i & 1 == 0)
        .filter_map(|(_, read)| match &read.held {
            Held::Tile(buffer, part) => Some((*buffer, part.as_ref())),
            Held::Input(_) => None,
        })
}

/// The kernel inputs that the ops behind a product on the array count as their
/// streams: those they read, and an operand the array takes through a view.
fn streams_beside<'a>(
    plan: &'a Plan,
    pass: &'a Pass,
    work: &Work,
) -> impl Iterator<Item = BufferId> + 'a {
    let taken = work.product_reads & !work.viewed_reads;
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
            sparse_drain: 0.,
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
            match layout.product.as_ref().filter(|_| work.product) {
                Some(product) => match product.unit {
                    Unit::Array => {
                        of_pass[id] = None;
                        continue;
                    }
                    Unit::Image => list.push(product::image(plan, id, product, h)),
                    Unit::Vector => list.push(product::dot(plan, layout, id, product, h)),
                    Unit::MatrixVector => {
                        list.push(product::dot(plan, layout, id, product, h));
                        // The placement considers only the dot products. The
                        // stream behind them still takes its time.
                        let stream = vector::stream(plan, layout, id, product, h);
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

// One slot per allocated buffer. A group may span several banks, and
// independent streams can share the part of a bank where their slots meet.
fn peaks(phase: &Phase, plan: &Plan, layout: &Layout, bank: i64) -> [f64; 2] {
    // Average the two slot layouts. Shallow members stay in region zero
    // when their double-buffered neighbours advance to the second region.
    let mut first = phase.floor;
    let mut second = phase.floor;
    // The array and the sparse unit both read the weight, and a pool may write
    // the tile it reads.
    let shared = |group: &&Vec<BufferId>| {
        group.len() > 1 || phase.sparse_drain > 0. || phase.words[group[0]] > phase.floor
    };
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

/// The cycles the busiest of the array, the vector unit and the host works.
fn busiest(plan: &Plan, works: &[Work], prices: &[Price]) -> i64 {
    let [mut array, mut vector, mut host] = [0; 3];
    for (pass, (work, price)) in plan.passes.iter().zip(works.iter().zip(prices)) {
        let engine = match (work.host_cycles, pass.units.product) {
            (Some(_), _) => &mut host,
            (_, Some(_)) => &mut array,
            _ => &mut vector,
        };
        *engine += plan.times(&pass.on) * work.host_cycles.unwrap_or(price.span);
    }
    array.max(vector).max(host)
}

impl Layout {
    pub fn new(plan: &Plan, program: &Program, h: &Hardware) -> Self {
        // The outlier filter ends with a vector of its own, also behind whole
        // ones that fill its tile (OutlierFilter.h).
        let packed = plan.sparse.filter(|sparse| sparse.counts.is_some());
        let filtered =
            |id| packed.is_some_and(|sparse| [sparse.data, sparse.indices].contains(&id));
        let size = |(id, buffer): (BufferId, &Buffer)| {
            let elements = buffer.elements() + i64::from(filtered(id));
            h.allocation(elements, i64::from(buffer.stored_as.bits))
        };
        let sizes: Vec<_> = plan.buffers.iter().enumerate().map(size).collect();
        let works: Vec<_> = plan
            .passes
            .iter()
            .map(|pass| Work::of(plan, program, pass))
            .collect();
        let rounds = plan.order.iter().copied().filter(|&id| works[id].product);
        Self {
            tails: placement::read_tails(plan, h, &sizes),
            product: Product::of(plan, program, &rounds.collect::<Vec<_>>()),
            sizes,
            works,
            groups: vec![],
            beside: OnceCell::new(),
            placing: OnceCell::new(),
        }
    }

    fn beside(&self, plan: &Plan, h: &Hardware) -> &Beside {
        self.beside.get_or_init(|| Beside::of(plan, self, h))
    }

    /// The fewest cycles the array works, as far as they are quickly known.
    pub fn least(&self, plan: &Plan, h: &Hardware) -> i64 {
        let product = self.product.as_ref().filter(|p| p.unit == Unit::Array);
        product.map_or(0, |product| product.least(plan, h))
    }

    /// The fewest cycles it works with these phases, whatever shares banks.
    pub fn array_works(&self, [fill, block, _]: &[Phase; 3], h: &Hardware) -> i64 {
        let product = self.product.as_ref();
        product.map_or(0, |product| product.array_works(fill.floor, block.floor, h))
    }

    /// What the array asks of the banks under the mapping the layout has.
    pub fn array_phases(&self, plan: &Plan, h: &Hardware) -> Option<[Phase; 3]> {
        let product = self.product.as_ref().filter(|p| p.unit == Unit::Array)?;
        Some(product::matrix_phases(plan, self, product, h, false))
    }

    /// Takes another mapping of the array's loops for the product.
    pub fn map(&mut self, mapping: &Mapping) {
        let Some(product) = &mut self.product else {
            return;
        };
        // The order of the blocks does not decide what shares banks.
        if product.map(mapping) {
            self.placing.take();
        }
    }
    /// The rows of inputs the array takes over all steps; None when the
    /// product runs elsewhere.
    pub fn fed(&self, h: &Hardware) -> Option<i64> {
        let product = self.product.as_ref().filter(|p| p.unit == Unit::Array)?;
        let tile: i64 = product.tile(h.array).iter().product();
        Some(product.runs * tile * product.taps())
    }

    /// Whether the buffers may fit with the slots they have now.
    pub fn may_fit(&self, plan: &Plan, h: &Hardware) -> bool {
        let slots = plan.buffers.iter().map(|buffer| buffer.slots);
        Room::of(slots, &self.sizes, &self.tails, h) != Room::None
    }

    /// Whether they fit under every mapping. Some that do not still fit under
    /// one.
    pub fn always_fits(&self, plan: &Plan, h: &Hardware) -> bool {
        let slots = plan.buffers.iter().map(|buffer| buffer.slots);
        placement::fits(slots, &self.sizes, &self.tails, h)
    }

    /// Gives every buffer its banks, for the slots it has now; false when they
    /// do not fit.
    pub fn place(&mut self, plan: &mut Plan, h: &Hardware) -> bool {
        self.groups.clear();
        let slots = plan.buffers.iter().map(|buffer| buffer.slots);
        let phases = || {
            let product = self.product.as_ref().filter(|p| p.unit == Unit::Array);
            let array = product.map(|product| {
                let phases = || product::matrix_phases(plan, self, product, h, true);
                self.placing.get_or_init(phases)
            });
            let beside = &self.beside(plan, h).list;
            array.into_iter().flatten().chain(beside).collect()
        };
        let groups = placement::place(slots, &self.sizes, &self.tails, h, phases);
        let Some(groups) = groups else { return false };
        for (id, group) in groups.iter().enumerate() {
            for &buffer in group {
                plan.buffers[buffer].bank_group = id;
            }
        }
        self.groups = groups;
        true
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
        // Each engine works on one thing at a time, the DMA too.
        if traffic.cycles > limit {
            return false;
        }
        let phases = Phases {
            beside: self.beside(plan, h),
            array,
        };
        let bank = h.bank_bytes;
        let cycles = |phase: &Phase| {
            let [first, second] = peaks(phase, plan, self, bank);
            (first + second) * 0.5
        };
        let mut array = None;
        if let (Some(product), Some(of_array)) = (&self.product, phases.array) {
            let Some(price) = self.array_price(plan, h, product, of_array, &cycles, limit) else {
                return false;
            };
            array = Some(price);
        }
        let units = || plan.passes.iter().map(|pass| pass.units);
        let rides = units().any(|units| units.product.is_some() && units.vector);
        let mut prices = vec![Price::default(); plan.passes.len()];
        for (id, price) in prices.iter_mut().enumerate() {
            let units = plan.passes[id].units;
            let own = phases.of_pass(id);
            *price = match (&array, &self.product) {
                (Some((_, price)), _) if self.works[id].product => {
                    let launch = i64::from(units.vector) * VECTOR_LAUNCH_CYCLES;
                    Price {
                        riding: if rides { price.riding + launch } else { 0 },
                        ..*price
                    }
                }
                (None, Some(product)) if self.works[id].product && product.unit == Unit::Image => {
                    self.image_price(plan, id, product, cycles(&own[0]), h)
                }
                (None, Some(product)) if units.product == Some(ProductUnit::MatrixVector) => {
                    // It streams output blocks to the vector unit.
                    Price {
                        span: cycles(&own[0]).ceil() as i64 + VECTOR_LAUNCH_CYCLES,
                        riding: cycles(&own[1]).ceil() as i64,
                        steps: ceil(product.columns, h.array[0]),
                        lead_steps: MVM_BUFFERED_BLOCKS,
                        first_row_steps: 1,
                        ..Price::default()
                    }
                }
                _ => self.vector_price(id, own.iter().map(&cycles), h),
            };
            price.engine = match units.product {
                None => Engine::None,
                Some(ProductUnit::Array) => Engine::Array,
                Some(ProductUnit::MatrixVector) => Engine::MatrixVector,
            };
            price.vector = units.vector;
        }
        if busiest(plan, &self.works, &prices) > limit {
            return false;
        }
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
            let array = array.as_mut().map(|(price, _)| price);
            if overlap::charge(plan, self, phases, bank, &windows, array, &mut prices) {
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

    /// The price all rounds of a product on the array share.
    fn array_price(
        &self,
        plan: &Plan,
        h: &Hardware,
        product: &Product,
        phases: &[Phase; 3],
        cycles: &impl Fn(&Phase) -> f64,
        limit: i64,
    ) -> Option<(ArrayPrice, Price)> {
        let [cold, body, stream] = phases;
        let first = product.ends[0];
        let [m, n, k] = product.tile(h.array);
        let [x, c, _] = product.blocked();
        let fill = cycles(cold);
        let prices = product::block_prices(plan, self, product, body, h.bank_bytes);
        let block = (prices[0] + prices[1]) * 0.5;
        if product.array_works(fill, block, h) > limit {
            return None;
        }
        let skew = h.skew();
        let blocks = product.blocks(h.array) as f64;
        let stall = product::tail_stall(plan, self, product, h, phases, prices);
        let steady = block * blocks + stall;
        let port = h.port(product.input_bits(plan));
        let (beats, parked) = product::tail_beats(plan, self, first, Some(product), h, port);
        let ride = cycles(stream);
        let riding = (ride > 0. && !product.staged(plan, self, first)).then_some(ride);
        let drain = if parked {
            (x * c) as f64 * riding.map_or(beats as f64, |v| v / (m * n) as f64)
        } else {
            0.
        };
        let drain = drain.max(body.sparse_drain);
        let block_rows = if k == 1 { x } else { x * c };
        let k = k * product.taps();
        let price = Price {
            spmm: plan.sparse.is_some(),
            fill: fill.ceil() as i64,
            span: steady.ceil() as i64,
            tail: skew + drain.ceil() as i64,
            skew,
            riding: ride.ceil() as i64,
            lead_steps: block_rows * k * (1 + i64::from(h.double_buffered)),
            first_row_steps: block_rows * (k - i64::from(!parked)),
            steps: m * n * k,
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
        product: &Product,
        cycles: f64,
        h: &Hardware,
    ) -> Price {
        let [ic, oc] = h.array;
        let vector = plan.passes[pass].units.vector;
        let rows = product.rows * ceil(product.columns, oc);
        let iterations = ceil(product.summed() * product.taps(), ic);
        let block = if h.accum_rows > 0 {
            rows.min(h.accum_rows)
        } else {
            rows
        };
        let riding = if vector {
            product::riding_cycles(plan, self, pass, h, product.rows * product.columns)
        } else {
            0
        };
        let mut price = Price {
            span: cycles.ceil() as i64,
            steps: iterations * rows,
            lead_steps: block * iterations * (1 + i64::from(h.double_buffered)),
            first_row_steps: block * (iterations - 1),
            riding: riding + i64::from(vector) * VECTOR_LAUNCH_CYCLES,
            ..Price::default()
        };
        if product.stem() {
            // Replication fills the first weight tile, then pushes it
            // through the array. The last 16x16 output tile drains once.
            let port = h.port(product.input_bits(plan));
            // Wider arrays shrink the outer feature loop before the
            // two inner passes, so an odd number of passes leaves one.
            let inner = gcd(product.columns / oc, 2);
            price.fill = product.filter_fetches(plan, inner, oc, port) + ic;
            price.skew = h.skew();
            let (beats, parked) = product::tail_beats(plan, self, pass, None, h, port);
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
        launches: impl ExactSizeIterator<Item = f64>,
        h: &Hardware,
    ) -> Price {
        let mut elapsed = 0.;
        let mut starts = Few::default();
        for cycles in launches {
            // It has room for the longest op, a layer norm.
            let _ = starts.push(elapsed);
            elapsed += cycles + VECTOR_LAUNCH_CYCLES as f64;
        }
        // Beside a product it is one launch, which starts with the product.
        if self.works[pass].product {
            starts.truncate(1);
        }
        // A bias, like a fused epilogue, sends the reduced outputs back
        // through the vector pipeline once per lane group.
        if let Some(product) = self.product.as_ref().filter(|_| self.works[pass].product) {
            if product.biased || self.works[pass].follows {
                let groups = ceil(product.columns, h.lanes);
                elapsed += ((groups - 1) * VECTOR_LAUNCH_CYCLES) as f64;
            }
        }
        for start in starts.iter_mut() {
            *start /= elapsed;
        }
        Price {
            span: elapsed.ceil() as i64,
            internal_starts: starts,
            ..Price::default()
        }
    }
}
