//! What a matmul or conv asks of the scratchpad's banks, on the array or on the
//! matrix-vector unit.
use super::bandwidth::{request, walk};
use super::traffic::elements;
use super::{
    follows, is_result, peaks, reads_beside, record_writes, streams_beside, Layout, Phase,
};
use crate::backend::voyager::hardware::{
    ceil, gcd, Hardware, BANK_SWITCH_CYCLES, DIRECT_PATH_BUFFER_ROWS, MOST_PIXELS, PACKED_WINDOWS,
    PIXEL_CHANNELS, SPMM_ROW_INPUT_FLOOR,
};
use crate::codegen::ir::folds::Taps;
use crate::codegen::ir::matrix::place;
use crate::codegen::ir::module::Module;
use crate::codegen::plan::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Unit {
    /// The array, with a mapping of its own loops.
    Array,
    /// The array on an image, in the order the toolchain fixes.
    Image,
    MatrixVector,
}

/// The loops of a [`Mapping`] a matrix op moves its blocks by: output columns
/// and rows (a matmul's rows), output channels and reduction.
const WINDOW_ROWS: usize = 1;
const BLOCK_LOOPS: [usize; 4] = [2, 3, 4, 5];
const L1: usize = 1;
const SCRATCHPAD: usize = 2;
const DRAM: usize = 3;
/// The place of a loop that takes no step at a level.
const NO_PLACE: i64 = 6;

/// The one matmul or conv of a kernel, on this tile.
#[derive(Clone, Debug)]
pub struct MatrixOpTile {
    pub unit: Unit,
    /// The first and the last of the passes that sum it up.
    pub ends: [PassId; 2],
    /// Elements of the tile: rows (or pixels) and features of the result, and
    /// the reduction.
    pub rows: i64,
    pub columns: i64,
    pub reduction: i64,
    /// How many of the rows lie next to each other: a line of an image.
    line: i64,
    /// The tiles of the reduction, each summed up in a pass of its own.
    rounds: i64,
    /// How often one of the rounds runs.
    pub runs: i64,
    /// Its loops take more than one step.
    moves: bool,
    column_axis: usize,
    line_axis: usize,
    /// The axis of an image's rows.
    height_axis: Option<usize>,
    window: Option<Taps>,
    groups: i64,
    /// The input channels one filter reads.
    depth: i64,
    activation: BufferId,
    weight: BufferId,
    /// Of the input and of the weight.
    scales: [Option<BufferId>; 2],
    /// The elements that share a scale.
    scale_block: i64,
    /// The share of the activation's elements the sparse unit adds.
    outlier_rate: f64,
    pub biased: bool,
    /// Per loop of `BLOCK_LOOPS`: the block the array's own buffers hold, and
    /// its place in the order in the scratchpad and in DRAM, 0 innermost.
    block: [i64; 4],
    inner: [i64; 4],
    outer: [i64; 4],
    /// The places in the array's own buffers of the window's columns and rows,
    /// then of `BLOCK_LOOPS`.
    places: [i64; 6],
    /// The rows of the window that step in the scratchpad: each brings a block's
    /// inputs again and weights of its own.
    window_steps: i64,
}

/// The place of the op of a pass that is a matmul or conv.
pub fn matrix_op_place(module: &Module, pass: &Pass) -> Option<usize> {
    pass.ops.iter().position(|op| {
        matches!(op.what, TileOp::Op(id) | TileOp::Unpadded(id)
            if module[id].target.is_matrix())
    })
}

/// The read an operand comes from, through the views in between.
pub fn read_of(pass: &Pass, mut operand: Operand) -> Option<usize> {
    loop {
        match operand {
            Operand::Read(read) => return Some(usize::from(read)),
            Operand::Made { op, .. } => operand = *pass.ops[usize::from(op)].operands.first()?,
            Operand::None => return None,
        }
    }
}

impl MatrixOpTile {
    pub fn of(plan: &Plan, module: &Module, passes: &[PassId]) -> Option<Self> {
        let (&first, &last) = (passes.first()?, passes.last()?);
        let pass = &plan.passes[first];
        let at = matrix_op_place(module, pass)?;
        let id = pass.ops[at].what.op()?;
        let args = module[id].named_values();
        let matrix = module.matrix(id).ok()??;
        let buffer = |argument: usize| match pass
            .reads
            .get(read_of(pass, *pass.ops[at].operands.get(argument)?)?)?
        {
            Read {
                held: Held::Tile(buffer, _),
                ..
            } => Some(*buffer),
            _ => None,
        };
        let named = |name| args.iter().position(|&(n, _)| n == name);
        let axis = |a: usize| plan.tile.get(a).copied().unwrap_or(1);
        let end = plan.tile.len();
        let window = module.taps(id).ok()?;
        let (column_axis, line_axis, height_axis) = match window {
            Some(_) => (1, 3, Some(2)),
            None => (end - 2, end.checked_sub(3)?, None),
        };
        let is_scaled = module[id].target.schema().position("block_size").is_some();
        let block: Option<i64> = match is_scaled {
            true => module[id].arg("block_size").ok()?,
            false => None,
        };
        let unit = match pass.units.matrix_op? {
            MatrixOpUnit::MatrixVector => Unit::MatrixVector,
            MatrixOpUnit::Array if plan.mapping.is_some() => Unit::Array,
            MatrixOpUnit::Array => Unit::Image,
        };
        let steps = |axis: usize| {
            let loops = plan.loops.iter().filter(|l| l.axis == axis);
            loops.map(|l| l.steps).product::<i64>()
        };
        let [activation, weight] = module.matrix_operands(id)?;
        let (activation, weight) = (buffer(activation)?, buffer(weight)?);
        let (mut columns, mut reduction) = (axis(column_axis), axis(end - 1));
        if unit == Unit::MatrixVector {
            // The length of a sum is that of a line of the tile the input is
            // read from, whatever a view makes of it.
            let mut dims = plan.buffers[activation].tile.iter().rev();
            let line = dims.find(|dim| dim.size > 1);
            reduction = line.map_or(1, |dim| dim.size);
            columns = plan.buffers[weight].elements() / reduction;
        }
        let rows = (0..end - 1).filter(|&a| a != column_axis).map(axis);
        let rows = rows.product();
        let mut matrix_op = Self {
            unit,
            ends: [first, last],
            rows,
            columns,
            reduction,
            // Without a window all rows are one line, of whatever dims they are.
            line: window.map_or(rows, |_| axis(line_axis)),
            rounds: steps(end - 1),
            runs: passes
                .iter()
                .map(|&id| plan.times(&plan.passes[id].on))
                .sum(),
            moves: plan.steps() > 1,
            column_axis,
            line_axis,
            height_axis,
            window,
            groups: matrix.groups(module),
            depth: match window {
                Some(_) => {
                    let shape = module.shape(matrix.weight);
                    shape[place(&matrix.orders[1], 'k', shape.len())?]
                }
                None => reduction,
            },
            activation,
            weight,
            scales: ["input_scale", "weight_scale"].map(|name| buffer(named(name)?)),
            scale_block: block.unwrap_or(1),
            outlier_rate: plan.sparse.map_or(0., |sparse| sparse.outlier_rate),
            biased: named("bias").is_some(),
            block: [1; 4],
            inner: [NO_PLACE; 4],
            outer: [NO_PLACE; 4],
            places: [NO_PLACE; 6],
            window_steps: 1,
        };
        if let Some(mapping) = &plan.mapping {
            matrix_op.map(mapping);
        }
        Some(matrix_op)
    }
    /// Takes the blocks and the orders of a mapping of the array's loops. True
    /// when the blocks are others.
    pub fn map(&mut self, mapping: &Mapping) -> bool {
        let before = self.block;
        self.block = BLOCK_LOOPS.map(|l| mapping.blocks[l][L1]);
        self.inner = BLOCK_LOOPS.map(|l| mapping.orders[l][SCRATCHPAD]);
        self.outer = BLOCK_LOOPS.map(|l| mapping.orders[l][DRAM]);
        self.places = std::array::from_fn(|l| mapping.orders[l][L1]);
        self.window_steps = mapping.blocks[WINDOW_ROWS][SCRATCHPAD];
        self.block != before
    }

    pub fn taps(&self) -> i64 {
        self.window.map_or(1, |w| w.size.iter().product())
    }
    /// The array repeats a filter on an image of three channels.
    pub fn replicated(&self) -> bool {
        self.depth == PIXEL_CHANNELS
            && self.groups == 1
            && self
                .window
                .is_some_and(|w| PACKED_WINDOWS.contains(&w.size))
    }
    pub fn stem(&self) -> bool {
        self.replicated() && self.window.is_some_and(|w| w.size == [7, 7])
    }
    /// The tile in rows, and in units of the array's columns and rows.
    pub fn tile(&self, [ic, oc]: [i64; 2]) -> [i64; 3] {
        [self.rows, self.columns / oc, self.reduction / ic]
    }
    /// The same for a block.
    pub fn blocked(&self) -> [i64; 3] {
        let [x, y, c, k] = self.block;
        [x * y, c, k]
    }
    pub fn blocks(&self, array: [i64; 2]) -> i64 {
        let ([rows, columns, _], [x, c, _]) = (self.tile(array), self.blocked());
        rows / x * columns / c
    }
    /// How many blocks use the weights the array's buffers hold. A column loop
    /// can sit between the two spatial loops: only spatial loops inside it
    /// reuse the weight, when the reduction fits.
    fn blocks_held(&self, h: &Hardware) -> i64 {
        let ([_, cols, depth], [_, c, k]) = (self.tile(h.array), self.blocked());
        if depth > k || self.window_steps > 1 {
            return 1;
        }
        let (counts, _) = self.block_order(cols / c);
        let reuse = (0..2).filter(|&i| self.inner[i] < self.inner[2]);
        reuse.map(|i| counts[i]).product()
    }
    /// What the array asks for its inputs and its weights: for the fill of its
    /// buffers and for a block, when so many blocks use the same weights.
    fn requests(&self, plan: &Plan, h: &Hardware, held: i64) -> [[f64; 2]; 2] {
        let ([_, cols, depth], [x, c, k]) = (self.tile(h.array), self.blocked());
        let [ic, oc] = h.array;
        let steps = depth / k * self.window_steps;
        let taps = self.taps() / self.window_steps;
        let bits = |i: BufferId| i64::from(plan.buffers[i].stored_as.bits);
        let (ib, wb) = (bits(self.activation), bits(self.weight));
        let port = h.port(ib);
        let inputs = request((x * k) as f64, ic * ib, k, depth * ic * ib / 8, port);
        let packed = if transposed(&plan.buffers[self.weight]) {
            0
        } else {
            c
        };
        let weights = request(
            (k * ic * c * taps) as f64,
            oc * wb,
            packed,
            cols * oc * wb / 8,
            port,
        );
        let block = [inputs * steps as f64, weights * steps as f64 / held as f64];
        [[inputs, weights], block]
    }
    /// The rows of a block that the loops of its columns and rows inside this
    /// place bring.
    fn rows_inside(&self, place: i64) -> i64 {
        let inside = (0..2).filter(|&i| self.places[2 + i] < place);
        inside.map(|i| self.block[i]).product()
    }
    /// The rows the array feeds before it loads other weights.
    fn rows_per_load(&self) -> i64 {
        let [fx, fy, _, _, c, k] = self.places;
        self.rows_inside(fx.min(fy).min(c).min(k))
    }
    /// The output rows a bank of the accumulator holds until they are final:
    /// all of a block when a part of the sum is a loop around the features.
    pub fn rows_held(&self, h: &Hardware) -> i64 {
        let [fx, fy, _, _, features, _] = self.places;
        let around = |place| place > features && place < NO_PLACE;
        let [_, _, depth] = self.tile(h.array);
        if depth > 1 || self.window_steps > 1 || around(fx) || around(fy) {
            let [x, c, _] = self.blocked();
            return x * c;
        }
        self.rows_inside(features)
    }
    /// The cycles the array computes a block without a wait, when it feeds so
    /// many rows before it loads other weights.
    fn block_cycles(&self, h: &Hardware, rows: i64) -> i64 {
        let [x, c, _] = self.blocked();
        let [_, _, depth] = self.tile(h.array);
        rows.max(h.array[0]) * (x / rows) * c * depth * self.taps()
    }
    /// The fewest cycles the array works on all its tiles, before the switches
    /// of its banks are counted.
    pub fn least(&self, plan: &Plan, h: &Hardware) -> i64 {
        let [fill, block] = self.requests(plan, h, self.blocks_held(h));
        let cycles = self.block_cycles(h, self.rows_per_load());
        let block = block[0].max(block[1]).max(cycles as f64);
        self.array_works(fill[0].max(fill[1]), block, h)
    }

    /// The cycles the array works on all its tiles, with so many for the first
    /// fill of its buffers and so many a block: it cannot overlap its own
    /// spans.
    pub fn array_works(&self, fill: f64, block: f64, h: &Hardware) -> i64 {
        if self.runs == 0 {
            return 0;
        }
        let steady = block * self.blocks(h.array) as f64;
        fill.ceil() as i64 + steady.ceil() as i64 * self.runs + h.skew()
    }
    pub fn input_bits(&self, plan: &Plan) -> i64 {
        i64::from(plan.buffers[self.activation].stored_as.bits)
    }
    /// The requests that bring so many passes over a replicated filter.
    pub fn filter_fetches(&self, plan: &Plan, passes: i64, oc: i64, port: i64) -> i64 {
        let bits = i64::from(plan.buffers[self.weight].stored_as.bits);
        self.taps() * self.depth * passes * ceil(oc * bits, port)
    }
    /// Input channels of a grouped conv's filter, over which it sums.
    pub fn summed(&self) -> i64 {
        self.reduction / self.groups
    }
    /// The matrix op stays in scratch when it is summed in one round.
    pub fn staged(&self, plan: &Plan, layout: &Layout, pass: PassId) -> bool {
        self.rounds == 1 && !is_result(&plan.buffers[layout.works[pass].output])
    }

    /// How many blocks lie along a line, a column of lines and the features,
    /// and which of the three moves slowest, next and fastest.
    fn block_order(&self, features: i64) -> ([i64; 3], [usize; 3]) {
        let [bx, by, _, _] = self.block;
        let counts = [self.line / bx, self.rows / self.line / by, features];
        let mut order = [2usize, 1, 0];
        let rows = self.inner[0].min(self.inner[1]);
        if self.window.is_some() {
            order.sort_unstable_by_key(|&i| -self.inner[i]);
        } else if self.inner[2] < rows && rows < NO_PLACE {
            order.swap(0, 2);
        }
        (counts, order)
    }
}

/// How far a conv's window reaches over so many outputs.
fn extent(window: &Taps, side: usize, outputs: i64) -> i64 {
    (outputs - 1) * window.stride[side] + window.dilation[side] * (window.size[side] - 1) + 1
}

/// A grid convolution with fewer channels than array rows feeds only
/// those rows. The DMA clips its halo independently of the on-chip tile.
pub fn image(plan: &Plan, pass: PassId, matrix_op: &MatrixOpTile, h: &Hardware) -> Phase {
    let depth = matrix_op.summed();
    let (pixels, out) = (matrix_op.rows, matrix_op.columns);
    let [rows, cols] = h.array;
    let feed = if matrix_op.replicated() {
        rows
    } else {
        rows.min(depth)
    };
    let cycles = if !matrix_op.replicated() {
        ceil(depth * matrix_op.taps() * pixels * out, cols * feed)
    } else if matrix_op.stem() {
        // Replication takes 16 positions for each window row, and two
        // reads of the window buffer on wide arrays.
        let passes = ceil(7, (rows / 4).min(MOST_PIXELS));
        pixels / 16 * 7 * passes * (if rows >= 16 { 18 } else { 16 }) * (out / cols)
    } else {
        pixels * 16 * (16 / (rows / 4).min(MOST_PIXELS)) * (out / cols)
    };
    let mut words = vec![0.; plan.buffers.len()];
    let run = &plan.passes[pass];
    let reads = run.reads.iter().filter_map(|read| match &read.held {
        Held::Tile(buffer, part) => Some((*buffer, part.as_ref())),
        Held::Input(_) => None,
    });
    let writes = run.writes.iter();
    for (i, part) in reads.chain(writes.map(|write| (write.into, write.part.as_ref()))) {
        let b = &plan.buffers[i];
        let bits = i64::from(b.stored_as.bits);
        let port = h.vector_port();
        words[i] = if i == matrix_op.activation {
            cycles * ceil(feed * bits, port)
        } else if matrix_op.scales[0] == Some(i) {
            ceil(cycles * feed, matrix_op.scale_block)
        } else {
            ceil(elements(b, part) * bits, port)
        } as f64;
    }
    Phase::new(cycles, plan.times(&run.on), words)
}

/// The matrix-vector unit fetches a lane group of weights for every feature, and holds the
/// activation.
pub fn dot(plan: &Plan, pass: PassId, matrix_op: &MatrixOpTile, h: &Hardware) -> Phase {
    let lanes = h.matrix_vector_lanes;
    let (n, k) = (matrix_op.columns, matrix_op.reduction);
    let chunks = ceil(k, lanes);
    let count = n * chunks;
    let port = h.vector_port();
    let bits = |i: BufferId| i64::from(plan.buffers[i].stored_as.bits);
    let run = &plan.passes[pass];
    let mut words = vec![0.; plan.buffers.len()];
    for read in &run.reads {
        let Held::Tile(i, part) = &read.held else {
            continue;
        };
        let i = *i;
        // An op behind the matrix op that reads one of its operands too streams
        // it once, beside the many times the matrix op does.
        if words[i] > 0. {
            continue;
        }
        words[i] = if i == matrix_op.weight {
            count * ceil(lanes * bits(i), port)
        } else if matrix_op.scales[1] == Some(i) {
            count * ceil(ceil(lanes, matrix_op.scale_block) * bits(i), port)
        } else {
            ceil(elements(&plan.buffers[i], part.as_ref()) * bits(i), port)
        } as f64;
    }
    let weight = bits(matrix_op.weight);
    let mut cycles = count * ceil(lanes * weight, port);
    let (row, chunk) = (k * weight / 8, lanes * weight / 8);
    // The last chunk is read whole, also where the row ends inside it.
    let reach = (n - 1) * row + chunks * chunk;
    if h.bank_bytes > 0 && reach > h.bank_bytes {
        let block = h.array[0].min(n);
        let mut previous = None;
        for start in (0..n).step_by(block as usize) {
            let (crossings, first, last) = walk(
                &[(chunks, chunk), ((n - start).min(block), row)],
                chunk,
                h.bank_bytes,
                start * row,
            );
            cycles +=
                BANK_SWITCH_CYCLES * (crossings + i64::from(previous.is_some_and(|b| b != first)));
            previous = Some(last);
        }
    }
    Phase::new(cycles, plan.times(&run.on), words)
}

/// The same address walk determines both the bank switches and how much
/// of each input-channel sweep lands on a shared bank.
struct OperandWalk {
    nest: [(i64, i64); 7],
    /// The last three loops of the nest, the outermost first.
    order: [usize; 3],
    width: i64,
    halo: [(usize, i64); 3],
    unit: i64,
    input: bool,
}

impl OperandWalk {
    /// The final spatial block along each axis clips its halo.
    fn block(&self, mut index: i64) -> (i64, [(i64, i64); 3]) {
        let [i, j, k, _, a, b, c] = self.nest;
        let mut scans = [a, b, c];
        let mut offset = 0;
        for ((count, stride), (axis, halo)) in [i, j, k].into_iter().zip(self.halo).rev() {
            let at = index % count;
            index /= count;
            offset += at * stride;
            if at + 1 < count {
                scans[axis].0 += halo;
            }
        }
        (offset, scans)
    }

    fn switches(&self, bank: i64) -> i64 {
        let bank = bank * self.unit;
        let [i, j, k, sweeps, a, b, c] = self.nest;
        if self.halo.iter().all(|v| v.1 == 0) {
            let [a, b, c] = self.order.map(|at| [a, b, c][at]);
            return walk(&[i, j, k, sweeps, a, b, c], self.width, bank, 0).0;
        }
        let mut total = 0;
        let mut last = 0;
        for index in 0..i.0 * j.0 * k.0 {
            let (offset, scans) = self.block(index);
            let [a, b, c] = self.order.map(|at| scans[at]);
            let (n, start, end) = walk(&[sweeps, a, b, c], self.width, bank, offset);
            total += n + i64::from(start != last);
            last = end;
        }
        total
    }

    /// The innermost requests are contiguous. Count complete planes,
    /// complete lines and the partial line before each bank boundary.
    fn add_loads(&self, index: i64, low: i64, high: i64, rate: f64, loads: &mut [(f64, f64)]) {
        let (offset, mut scans) = self.block(index);
        if self.input {
            scans.rotate_left(1);
        }
        let [(ny, dy), (nx, dx), (n, _)] = scans;
        let row = self.width * n;
        let plane = row * nx;
        let total = plane * ny;
        let span = (ny - 1) * dy + (nx - 1) * dx + row;
        let low = low * self.unit - offset;
        let high = high * self.unit - offset;
        let (sweeps, step) = self.nest[3];
        if high <= 0 || low >= span + (sweeps - 1) * step {
            return;
        }
        let before = |end: i64| {
            if end <= 0 {
                return 0;
            }
            if end >= span {
                return total;
            }
            let left = end % dy;
            end / dy * plane + (left / dx * row + (left % dx).min(row)).min(plane)
        };
        for (sweep, (sum, max)) in loads.iter_mut().enumerate() {
            let start = sweep as i64 * step;
            let part = before(high - start) - before(low - start);
            let words = rate * (part as f64 / total as f64);
            *sum += words;
            *max = max.max(words);
        }
    }
}

fn operand_walk(
    matrix_op: &MatrixOpTile,
    plan: &Plan,
    h: &Hardware,
    buffer: BufferId,
    port: i64,
) -> OperandWalk {
    let b = &plan.buffers[buffer];
    let bits = i64::from(b.stored_as.bits);
    let input = buffer == matrix_op.activation || matrix_op.scales[0] == Some(buffer);
    let [_, cols, depth] = matrix_op.tile(h.array);
    let [bx, by, c, k] = matrix_op.block;
    let [ic, oc] = h.array;
    let (counts, order) = matrix_op.block_order(cols / c);
    let scale = matrix_op.scales.contains(&Some(buffer));
    let scale_block = if scale { matrix_op.scale_block } else { 1 };
    // Count in bits times the scale block to keep fractional scale strides exact.
    let unit = 8 * scale_block;
    let channels = k * ic;
    let nk = depth / k;
    let pack = |lanes: i64, bound| {
        let n = port / gcd(lanes * bits, port);
        if !scale && bound % n == 0 {
            n
        } else {
            1
        }
    };
    if !input {
        let pitch = cols * oc * bits;
        let pw = if transposed(b) { 1 } else { pack(oc, c) };
        let width = oc * pw * bits * scale_block;
        let [i, j, l] = order.map(|i| {
            if i == 2 {
                (counts[i], c * oc * bits * scale_block)
            } else if nk == 1 && matrix_op.inner[i] < matrix_op.inner[2] {
                (1, 0)
            } else {
                (counts[i], 0)
            }
        });
        // Each tap has a full IC by OC weight plane.
        let nest = [
            i,
            j,
            l,
            (nk, channels * pitch),
            (matrix_op.taps(), nk * channels * pitch),
            (ceil(channels, scale_block), pitch * scale_block),
            (c / pw, width),
        ];
        return OperandWalk {
            nest,
            order: [0, 1, 2],
            width,
            halo: [(0, 0); 3],
            input,
            unit,
        };
    }
    // A point filter skips to the next output's input. Larger filters
    // stream the entire window, clipping the final halo on each axis.
    let side = |i: usize, n: i64, step: i64| {
        let Some(s) = &matrix_op.window else {
            return (n, step, n * step, 0);
        };
        let stride = s.stride[i];
        if s.size[i] == 1 {
            (n, stride * step, n * stride * step, 0)
        } else {
            (extent(s, i, n), step, n * stride * step, stride - 1)
        }
    };
    let pitch = nk * channels * bits;
    let x = counts[0] * bx;
    let line = matrix_op.window.as_ref().map_or(x, |s| extent(s, 1, x)) * pitch;
    let (sx, dx, ox, extra_x) = side(1, bx, pitch);
    let (sy, dy, oy, extra_y) = side(0, by, line);
    let [i, j, l] = order.map(|i| (counts[i], [ox, oy, 0][i]));
    let halo = order.map(|i| {
        if counts[i] == 1 {
            (0, 0)
        } else {
            [(2, extra_x), (1, extra_y), (0, 0)][i]
        }
    });
    let chunk = if scale { scale_block } else { ic * pack(ic, k) };
    let width = chunk * bits;
    let nest = [
        i,
        j,
        l,
        (nk, channels * bits),
        (ceil(channels, chunk), width),
        (sy, dy),
        (sx, dx),
    ];
    // A loop that takes no step in the buffers may still read a window's reach.
    let mut order = [0, 1, 2];
    let [_, _, px, py, _, pk] = matrix_op.places;
    order.sort_by_key(|&at| -[pk, py, px][at]);
    OperandWalk {
        nest,
        order,
        width,
        halo,
        input,
        unit,
    }
}

/// The load swaps the last two dims of the operand, whose rows then no longer
/// pack a request.
fn transposed(buffer: &Buffer) -> bool {
    let order = buffer.load.and_then(|load| load.moves.order);
    order.is_some_and(|order| match &order[..] {
        [kept @ .., last, above] => last > above && kept.iter().copied().eq(0..kept.len()),
        _ => false,
    })
}

/// The fill of the array's buffers, the steady state of its blocks and the
/// stream of the vector unit behind it. `placing` prices the banks before the
/// block order is known: every block fetches its weights, no bank changes.
pub fn matrix_phases(
    plan: &Plan,
    layout: &Layout,
    matrix_op: &MatrixOpTile,
    h: &Hardware,
    placing: bool,
) -> [Phase; 3] {
    let sizes = &layout.sizes;
    let [first, last] = matrix_op.ends;
    let (matrix, finish) = (&plan.passes[first], &plan.passes[last]);
    let [rows, cols, depth] = matrix_op.tile(h.array);
    let (a, w) = (matrix_op.activation, matrix_op.weight);
    let [x, c, k] = matrix_op.blocked();
    let [ic, oc] = h.array;
    let [nx, nc, nk] = [rows / x, cols / c, depth / k];
    let taps = matrix_op.taps();
    let [bx, by, _, _] = matrix_op.block;
    let (counts, order) = matrix_op.block_order(nc);
    let mut fill = vec![0.; sizes.len()];
    let mut block = fill.clone();
    let mut ride = fill.clone();
    let bits = |i: BufferId| i64::from(plan.buffers[i].stored_as.bits);
    let port = h.port(bits(a));
    let bus = |amount, bits| ceil(amount * bits, port) as f64;
    let bank = if placing { 0 } else { h.bank_bytes };
    let blocks = (nx * nc) as f64;
    let held = if placing { 1 } else { matrix_op.blocks_held(h) };
    let [of_fill, of_block] = matrix_op.requests(plan, h, held);
    for (at, i) in [a, w].into_iter().enumerate() {
        fill[i] += of_fill[at];
        block[i] += of_block[at];
        if bank > 0 && sizes[i] > bank {
            let scan = operand_walk(matrix_op, plan, h, i, port);
            block[i] += (scan.switches(bank) * BANK_SWITCH_CYCLES) as f64 / blocks;
        }
    }
    let gathered = |i| {
        let arrays = plan.sparse.map(|s| [s.data, s.indices, s.pointers]);
        arrays.is_some_and(|arrays| arrays.contains(&i))
    };
    for (at, read) in matrix.reads.iter().enumerate() {
        let Held::Tile(i, _) = read.held else {
            continue;
        };
        if layout.works[first].matrix_op_reads >> at & 1 == 0 || i == a || i == w || gathered(i) {
            continue;
        }
        if matrix_op.scales[0] == Some(i) {
            fill[i] = ceil(x * k * ic, matrix_op.scale_block) as f64;
            block[i] = fill[i] * nk as f64;
        } else if matrix_op.scales[1] == Some(i) {
            fill[i] = request(
                (k * ic * c * taps) as f64 / matrix_op.scale_block as f64,
                oc * bits(i),
                0,
                cols * oc * bits(i) / 8,
                port,
            );
            block[i] = fill[i] * nk as f64 / held as f64;
        } else {
            block[i] = bus(c * oc, bits(i)) / matrix_op.rounds as f64;
        }
    }
    let out = layout.works[first].output;
    let partial = matrix_op.rounds > 1 && finish.units.vector;
    let staged = matrix_op.staged(plan, layout, last);
    let lanes = rows * cols;
    block[out] = bus(x * c * oc, bits(out)) * if partial { 2. } else { 1. };
    if partial {
        ride[out] = bus(lanes * oc, bits(out));
    }
    // A staged result goes to scratch. Only the finishing dispatch
    // writes the output and pays for its additional input streams.
    if finish.units.vector && !staged {
        // Each MX vector produces one scale. The final reduction round
        // writes the scales alongside the codes on a separate port.
        if let Some(scale) = layout.works[last].scale {
            ride[scale] += lanes as f64;
            if !partial {
                block[scale] += (x * c) as f64;
            }
        }
        let dst = layout.works[last].output;
        ride[dst] += bus(lanes * oc, bits(dst));
    }
    if !staged {
        // Of the other tiles only those that are loaded count: the running sum
        // is counted above, and what the kernel makes in the pass that makes it.
        for i in streams_beside(plan, finish, &layout.works[last]) {
            let b = &plan.buffers[i];
            let along_x = follows(plan, b, matrix_op.line_axis);
            let along_y = matrix_op.height_axis.is_some_and(|a| follows(plan, b, a));
            let along_c = follows(plan, b, matrix_op.column_axis);
            let width = if along_c { oc * bits(i) } else { bits(i) };
            let words = |x, y, c| {
                let rows = (if along_x { x } else { 1 }) * (if along_y { y } else { 1 });
                if along_c {
                    request((rows * c) as f64, width, 0, ceil(cols * width, 8), port)
                } else {
                    bus(rows, bits(i))
                }
            };
            let mut switches = 0.;
            if bank > 0 && sizes[i] > bank {
                let sc = if along_c { width } else { 0 };
                let pitch = if along_c { cols * width } else { width };
                let sx = if along_x { pitch } else { 0 };
                let sy = if along_y {
                    pitch.max(counts[0] * bx * sx)
                } else {
                    0
                };
                let row = ceil(width, 8) * 8;
                let crossings = if partial {
                    let nest = [(counts[1] * by, sy), (counts[0] * bx, sx), (cols, sc)];
                    walk(&nest, row, bank * 8, 0).0
                } else {
                    let stride = [bx * sx, by * sy, c * sc];
                    let [u, v, w] = order.map(|a| (counts[a], stride[a]));
                    let [_, _, px, py, pc, _] = matrix_op.places;
                    let mut inner = [(pc, (c, sc)), (py, (by, sy)), (px, (bx, sx))];
                    inner.sort_by_key(|&(place, _)| -place);
                    let [d, e, f] = inner.map(|(_, scan)| scan);
                    walk(&[u, v, w, d, e, f], row, bank * 8, 0).0
                };
                switches = (crossings * (BANK_SWITCH_CYCLES + 1 - ceil(row, port)).max(1)) as f64;
            }
            ride[i] += words(counts[0] * bx, counts[1] * by, cols) + switches;
            if !partial {
                block[i] += words(bx, by, c) + switches / blocks;
            }
        }
    }

    let mut busiest = block.iter().copied().fold(0., f64::max);
    let mut drain = 0.;
    if let Some(sparse) = &plan.sparse {
        let mean = (depth * ic) as f64 * matrix_op.outlier_rate;
        let gathers = ceil(oc * bits(w), port) as f64;
        let banks = if h.bank_bytes > 0 {
            ceil(sizes[w], h.bank_bytes)
        } else {
            1
        };
        let switch = BANK_SWITCH_CYCLES as f64 * (1. - 1. / banks as f64);
        let positions = (x * c) as f64;
        let mut gather = |i: BufferId, words: f64| {
            block[i] += words;
            if !placing {
                busiest = busiest.max(words);
            }
        };
        gather(w, positions * mean * gathers);
        let pointers = (port / bits(sparse.pointers)).max(1);
        gather(
            sparse.pointers,
            positions * (1. / (pointers - 1).max(1) as f64),
        );
        for i in [sparse.data, sparse.indices] {
            gather(
                i,
                positions * (mean / (port / bits(i)).max(1) as f64).ceil(),
            );
        }
        drain = x as f64 * (mean * (gathers + switch) + 1.).max(SPMM_ROW_INPUT_FLOOR);
    }
    // What shares banks is weighed on the usual order of the buffers' loops.
    let fed = if placing {
        x
    } else {
        matrix_op.rows_per_load()
    };
    let burst = fed.max(ic) * c;
    let parts = if taps > 1 { c } else { 1 };
    let (beats, parked) = tail_beats(plan, layout, first, Some(matrix_op), h, port);
    let stall = if parked {
        0
    } else {
        let rows = fed * c / parts - DIRECT_PATH_BUFFER_ROWS;
        parts * (rows * beats - burst / parts).max(0)
    };
    let cycles = matrix_op.block_cycles(h, fed) + stall;
    let mut body = Phase::new(cycles, matrix_op.runs * nx * nc, block);
    // Each unit fetches on its own; which buffers share banks is weighed
    // without the sparse unit's pace.
    body.floor = body.base.max(busiest);
    if !placing {
        body.floor = body.floor.max(c as f64 * drain);
    }
    let stream = if !finish.units.vector {
        0
    } else if staged {
        riding_cycles(plan, layout, last, h, lanes * oc)
    } else {
        lanes
    };
    [
        Phase::new(0, 1, fill),
        body,
        Phase::new(stream, plan.times(&finish.on), ride),
    ]
}

/// The direct path needs one beat on every active port
/// (MatrixOps.h::should_use_direct_path). Include both side fetches.
/// An MX scale adds one beat on the output side. A simultaneous
/// operand read competes with that total, not just the code write.
/// Only the width of an individual port determines parking.
pub fn tail_beats(
    plan: &Plan,
    layout: &Layout,
    pass: PassId,
    array: Option<&MatrixOpTile>,
    h: &Hardware,
    port: i64,
) -> (i64, bool) {
    let bits = |i: BufferId| i64::from(plan.buffers[i].stored_as.bits);
    let work = &layout.works[pass];
    let output = ceil(h.array[1] * bits(work.output), port);
    let pass = &plan.passes[pass];
    let read = match array {
        Some(matrix_op) => streams_beside(plan, pass, work)
            .map(
                |i| match follows(plan, &plan.buffers[i], matrix_op.column_axis) {
                    true => ceil(h.array[1] * bits(i), port),
                    false => ceil(bits(i), port),
                },
            )
            .max(),
        None => reads_beside(pass, work)
            .map(|(i, _)| ceil(h.array[1] * bits(i), port))
            .max(),
    };
    let read = read.unwrap_or(0);
    let write = output + i64::from(work.scale.is_some());
    let parked = h.double_buffered && output.max(read) > 1;
    (write.max(read), parked)
}

/// A vector tail without a bank layout runs at its busiest port's pace,
/// receiving at most one array row per cycle.
pub fn riding_cycles(
    plan: &Plan,
    layout: &Layout,
    pass: PassId,
    h: &Hardware,
    elements: i64,
) -> i64 {
    let groups = ceil(elements, h.lanes);
    let vector = |i: BufferId| h.lanes * i64::from(plan.buffers[i].stored_as.bits);
    let work = &layout.works[pass];
    let reads = reads_beside(&plan.passes[pass], work)
        .map(|(i, _)| ceil(vector(i), h.vector_port()))
        .max()
        .unwrap_or(0);
    let writes = record_writes(vector(work.output), h.vector_port() / 8);
    ceil(elements, h.array[1])
        .max(groups * reads)
        .max((groups as f64 * writes).ceil() as i64)
}

/// Each sweep grants the tail one round per grant of the busiest
/// stream, or all free cycles if greater. The last sweeps up any rest.
fn landing_cost(loads: &[(f64, f64)], mut left: f64, grant: f64, compute: f64, price: f64) -> f64 {
    let mut own = 0.;
    let mut added = 0.;
    for (sweep, &(pending, busiest)) in loads.iter().enumerate() {
        let base = pending.max(compute);
        own += base;
        let landed = if sweep + 1 == loads.len() {
            left
        } else {
            left.min((grant * busiest).max(compute - pending))
        };
        left -= landed;
        added += (pending + landed).max(compute) - base;
    }
    (added - (price - own).max(0.)).max(0.)
}

/// The array waits for every input and input-scale beat. At a CSR
/// read rate r on the same bank, n input beats lose n*r/(1-r) cycles.
fn sparse_floor(
    plan: &Plan,
    layout: &Layout,
    matrix_op: &MatrixOpTile,
    sparse: &Sparse,
    bank: i64,
    body: &Phase,
    prices: &mut [f64; 2],
) {
    let sizes = &layout.sizes;
    let slots = |i: BufferId| plan.buffers[i].slots;
    let reads = [sparse.pointers, sparse.indices, sparse.data];
    for (slot, price) in prices.iter_mut().enumerate() {
        let mut array = body.base;
        let mut floor = *price;
        let groups = layout.groups.iter();
        for g in groups.filter(|g| g.iter().any(|i| reads.contains(i))) {
            let spans = || {
                let mut end = 0;
                g.iter().map(move |&i| {
                    let start = end;
                    end += sizes[i];
                    (i, start, end)
                })
            };
            for (i, start, end) in spans() {
                if i != matrix_op.activation && Some(i) != matrix_op.scales[0] {
                    continue;
                }
                let mut lost = 0.;
                for b in start / bank..ceil(end, bank) {
                    let share = |lo: i64, hi: i64| {
                        (hi.min((b + 1) * bank) - lo.max(b * bank)).max(0) as f64 / (hi - lo) as f64
                    };
                    let beats = spans()
                        .filter(|&(j, _, _)| {
                            reads.contains(&j)
                                && sizes[j] > 0
                                && (slot == 0 || slots(j) == slots(i))
                        })
                        .map(|(j, lo, hi)| body.words[j] * share(lo, hi))
                        .sum::<f64>();
                    let rate = beats / *price;
                    lost += body.words[i] * share(start, end) * rate / (1. - rate);
                }
                array += lost;
                floor = floor.max(body.words[i] + lost);
            }
        }
        *price = floor.max(array);
    }
}

/// The cycles of one block in steady state, in either slot of the buffers.
pub fn block_prices(
    plan: &Plan,
    layout: &Layout,
    matrix_op: &MatrixOpTile,
    body: &Phase,
    bank: i64,
) -> [f64; 2] {
    let mut prices = peaks(body, plan, layout, bank);
    if let Some(sparse) = &plan.sparse {
        sparse_floor(plan, layout, matrix_op, sparse, bank, body, &mut prices);
    }
    prices
}

/// The previous block's output and riding inputs burst onto the banks
/// serving this block's operand fetches. Charge only the cycles beyond
/// the room already included in the block price.
pub fn tail_stall(
    plan: &Plan,
    layout: &Layout,
    matrix_op: &MatrixOpTile,
    h: &Hardware,
    [fill, body, ride]: &[Phase; 3],
    prices: [f64; 2],
) -> f64 {
    let sizes = &layout.sizes;
    let bits = |i: BufferId| i64::from(plan.buffers[i].stored_as.bits);
    let [first, last] = matrix_op.ends;
    let [x, c, d] = matrix_op.blocked();
    let sweeps = matrix_op.tile(h.array)[2] / d;
    let blocks = matrix_op.blocks(h.array);
    let bank = h.bank_bytes;
    if sweeps == 1 || bank == 0 {
        return 0.;
    }
    // A split reduction bursts the running sum its last round finishes in
    // place. A tile staged in scratch leaves the array with no tail.
    let out = layout.works[first].output;
    let written_last = |i| plan.passes[last].writes.iter().any(|write| write.into == i);
    let tail = |i: usize| {
        body.words[i] > 0.
            && if matrix_op.rounds > 1 {
                i == out && written_last(i)
            } else {
                is_result(&plan.buffers[out]) && (i == out || ride.words[i] > 0.)
            }
    };
    let groups = layout.groups.iter().filter(|g| {
        g.len() > 1 && g.iter().any(|&i| fill.words[i] > 0.) && g.iter().any(|&i| tail(i))
    });
    if groups.clone().next().is_none() {
        return 0.;
    }
    let port = h.port(bits(matrix_op.activation));
    let input = |i: usize| i == matrix_op.activation || matrix_op.scales[0] == Some(i);
    let held = |i| {
        matrix_op.moves
            && if input(i) {
                matrix_op.outer[2] == 0
            } else {
                matrix_op.outer[..2].contains(&0)
            }
    };
    let held_slots = groups
        .clone()
        .flat_map(|g| g.iter().copied())
        .filter(|&i| fill.words[i] > 0. && held(i))
        .map(|i| plan.buffers[i].slots)
        .max()
        .unwrap_or(1);
    let compute = body.base / sweeps as f64;
    let mut lost = 0.;
    let mut stalls = Vec::new();
    let mut streams = Vec::new();
    let mut loads = Vec::new();
    let mut split = Vec::new();
    // Equal-depth groups repeat the same layout on every slot.
    let mixed = layout.groups.iter().any(|g| {
        g.windows(2)
            .any(|w| plan.buffers[w[0]].slots != plan.buffers[w[1]].slots)
    });
    let layouts = if mixed { 2 } else { 1 };
    for (slot, &price) in prices[..layouts].iter().enumerate() {
        let slot = slot as i64;
        for held_slot in 0..held_slots {
            stalls.clear();
            for group in groups.clone() {
                let region = ceil(group.iter().map(|&i| sizes[i]).sum(), bank) * bank;
                let depth = group
                    .iter()
                    .map(|&i| plan.buffers[i].slots)
                    .fold(1, i64::max);
                // The last block meets the next step's refetched streams.
                for next in 0..=i64::from(matrix_op.moves) {
                    let numbers = if next == 0 { 1..blocks } else { 0..1 };
                    if numbers.is_empty() {
                        continue;
                    }
                    for start in (0..region * depth.min(slot + 1)).step_by(bank as usize) {
                        let mut offset = 0;
                        let mut tail_words = 0.;
                        let mut issued = 0f64;
                        let mut spread = 0.;
                        let mut sum = 0.;
                        let mut max = 0f64;
                        streams.clear();
                        for &i in group {
                            let b = &plan.buffers[i];
                            let stream = fill.words[i] > 0.;
                            let at = if tail(i) {
                                slot
                            } else if stream && held(i) {
                                held_slot
                            } else {
                                slot + next
                            };
                            let base = offset + at % b.slots * region;
                            offset += sizes[i];
                            let low = (start - base).max(0);
                            let high = (start + bank - base).min(sizes[i]);
                            if low >= high {
                                continue;
                            }
                            let share = (high - low) as f64 / sizes[i] as f64;
                            let words = body.words[i];
                            if stream {
                                let rate = words / sweeps as f64;
                                sum += rate;
                                max = max.max(rate);
                                streams.push((i, rate, low, high));
                            } else if tail(i) {
                                tail_words += words * share;
                                let requests = if i == out {
                                    ceil(x * c * h.array[1] * bits(i), port) as f64
                                } else if is_result(b) {
                                    ceil(x * c * h.array[1], matrix_op.scale_block) as f64
                                } else if follows(plan, b, matrix_op.column_axis) {
                                    (x * c) as f64
                                } else {
                                    words
                                };
                                issued = issued.max(requests * share);
                            } else {
                                spread += words * share / sweeps as f64;
                            }
                        }
                        if tail_words == 0. || streams.is_empty() {
                            continue;
                        }
                        let grant = tail_words / issued;
                        let free = compute - sum - spread;
                        if free >= grant * max && tail_words <= sweeps as f64 * free {
                            continue;
                        }
                        stalls.resize(blocks as usize, 0f64);
                        split.clear();
                        let mut whole = (spread, 0f64);
                        for &(i, rate, lo, hi) in &streams {
                            if hi - lo == sizes[i] {
                                whole.0 += rate;
                                whole.1 = whole.1.max(rate);
                            } else {
                                let scan = operand_walk(matrix_op, plan, h, i, port);
                                split.push((scan, rate, lo, hi));
                            }
                        }
                        let mut cost = 0.;
                        for number in numbers.clone() {
                            if !split.is_empty() || number == numbers.start {
                                loads.clear();
                                loads.resize(sweeps as usize, whole);
                                for (scan, rate, lo, hi) in &split {
                                    scan.add_loads(number, *lo, *hi, *rate, &mut loads);
                                }
                                cost = landing_cost(&loads, tail_words, grant, compute, price);
                            }
                            let at = &mut stalls[number as usize];
                            *at = at.max(cost);
                        }
                    }
                }
            }
            lost += stalls.iter().sum::<f64>();
        }
    }
    // Sums that differ by rounding alone are no stall.
    const LEAST_STALL: f64 = 1e-6;
    let stall = lost / (layouts as i64 * held_slots) as f64;
    if stall < LEAST_STALL {
        return 0.;
    }
    stall
}
