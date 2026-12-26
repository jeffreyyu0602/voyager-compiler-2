//! The matmul or conv of a kernel: how its operands are loaded, which ops run
//! in front of it, beside it and behind it, and the tiles worth trying.
use super::loops::{Entry, Limits, Nest, Space, Start};
use super::mapping::Split;
use super::moves::{Combined, Load};
use super::rewrites::Draft;
use super::sparse::{Blocks, SparseInput};
use super::Way;
use crate::backend::voyager::hardware::{ceil, lcm, Hardware, SPMM_SCALE_ROWS, SPMM_SUM_STEPS};
use crate::backend::voyager::program::{
    Arg, Conv, Gemm, Kernel, OpId, OpKind, Program, Source, ValueId,
};
use crate::backend::voyager::refusal::Refusal;
use crate::codegen::plan::{Dim, Few, Loop, Moves, Pad, Plan, ProductUnit, Tile};

/// What an operand is to the product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Input,
    Weight,
    /// The scale and the zero point of the codes the unit decodes itself.
    CodeScale,
    CodeZero,
    InputScale,
    WeightScale,
    Bias,
    /// The entries of the sparse input, their columns, and where each row of
    /// them starts.
    Entries,
    Columns,
    Pointers,
}
impl Role {
    /// The name the refusals and the checks use.
    pub fn name(self) -> &'static str {
        match self {
            Self::Input => "x",
            Self::Weight => "w",
            Self::CodeScale => "dq1",
            Self::CodeZero => "dq2",
            Self::InputScale => "input_scale",
            Self::WeightScale => "weight_scale",
            Self::Bias => "bias",
            Self::Entries => "A_data",
            Self::Columns => "A_indices",
            Self::Pointers => "A_indptr",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Operand {
    pub role: Role,
    /// The value the op names.
    pub value: ValueId,
    /// The swap and repeats its load does. They are its own: another op that
    /// reads the value has a load that does them too.
    pub load: Option<Load>,
    /// By dim of the value.
    dims: Vec<Along>,
}

/// How a dim of an operand follows a loop: a tile of `n` steps of the loop
/// reads `(n - 1) * stride + reach` elements, or as many blocks of them as
/// share one of the operand's own.
#[derive(Clone, Copy, Debug)]
struct Along {
    /// None for a dim that every tile holds whole.
    axis: Option<usize>,
    block: i64,
    stride: i64,
    reach: i64,
    padding: i64,
}
impl Along {
    fn new(axis: Option<usize>) -> Self {
        Self {
            axis,
            block: 1,
            stride: 1,
            reach: 1,
            padding: 0,
        }
    }
}

impl Operand {
    /// The value its load reads.
    pub fn source(&self) -> ValueId {
        self.load.as_ref().map_or(self.value, |load| load.input)
    }
}

#[derive(Clone, Debug)]
pub struct Matrix {
    pub op: OpId,
    /// In the order a pass reads them.
    pub operands: Vec<Operand>,
    /// The dequantize of the weight that the matrix-vector unit does.
    pub decode: Option<OpId>,
    /// The ops the operands are computed from.
    pub before: Vec<OpId>,
    /// Groups of ops on the tiles of the operands.
    pub beside: Vec<Vec<OpId>>,
    pub behind: Vec<OpId>,
    /// A batch dim whose elements share a tile of an operand by so many: these
    /// may step inside rows and features.
    pub split_batch: Option<(usize, i64)>,
    /// The unit that sums one row, None for dot products of the vector unit.
    one_row: Option<ProductUnit>,
    /// Every tile is one row: the op has no more, or the array does not take
    /// its operands.
    by_rows: bool,
    /// The output writer stores the heads a permute behind the product splits.
    pub stores_split: bool,
    pub sparse: Option<SparseInput>,
    /// How many neighbouring pixels of an image of three channels share a row
    /// of the tile, for a conv whose filter the array repeats over them.
    pub pixels: Option<i64>,
}

/// The loops of a conv.
const BATCH: usize = 0;
pub const FEATURES: usize = 1;
pub const ROWS: usize = 2;
pub const COLUMNS: usize = 3;
pub const CHANNELS: usize = 4;

/// The orders of so many things, by the place of each, in dictionary order.
pub fn permutations(count: usize) -> Vec<Vec<usize>> {
    let mut orders = vec![vec![]];
    for _ in 0..count {
        let longer = |order: Vec<usize>| {
            let left = (0..count).filter(|place| !order.contains(place));
            left.map(|place| [&order[..], &[place]].concat())
                .collect::<Vec<_>>()
        };
        orders = orders.into_iter().flat_map(longer).collect();
    }
    orders
}

/// Whether the output writer can store a permute that turns `[.., R, H, D]`
/// into `[.., H, R, D]`: it writes D in whole vectors, at addresses that D, a
/// power of two, tells apart.
pub fn swaps_heads(order: &[usize], shape: &[i64], hardware: &Hardware) -> bool {
    let Some(first) = shape.len().checked_sub(3) else {
        return false;
    };
    let swapped = order
        .iter()
        .copied()
        .eq((0..first).chain([first + 1, first, first + 2]));
    let [rows, heads, depth] = [shape[first], shape[first + 1], shape[first + 2]];
    let vectors = depth.count_ones() == 1 && depth % hardware.array[1] == 0;
    swapped && rows > 1 && heads > 1 && vectors
}

/// The order that swaps the last two of `rank` dims.
fn swap(rank: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..rank).collect();
    if rank > 1 {
        order.swap(rank - 1, rank - 2);
    }
    order
}

impl Load {
    /// Whether it only repeats dims, and swaps the last two at most.
    fn repeats(&self) -> bool {
        let Combined {
            copy,
            order,
            repeat,
            pieces,
        } = &self.moves;
        let plain = *copy == Moves::default() && pieces.is_none();
        let ordered = order.is_sorted() || order.iter().copied().eq(swap(order.len()));
        plain && ordered && repeat.iter().any(|&times| times > 1)
    }
}

impl Matrix {
    /// The matmul or conv of a kernel, if it has one.
    pub fn new(
        draft: &Draft,
        loads: &[Load],
        kernel: &Kernel,
        hardware: &Hardware,
    ) -> Option<Self> {
        let program = &draft.program;
        let op = draft.product()?;
        let codes = draft.multiplies_codes(op);
        let sparse = SparseInput::new(draft, op, kernel);
        // The sparse unit corrects what the array sums, whatever the rows.
        let one_row = match sparse {
            Some(_) => Some(ProductUnit::Array),
            None => codes.then_some(ProductUnit::MatrixVector),
        };
        let by_rows = sparse.is_none() && is_row(draft, op);
        let mut matrix = Self {
            op,
            operands: vec![],
            decode: None,
            before: vec![],
            beside: vec![],
            behind: vec![],
            split_batch: None,
            one_row,
            by_rows: by_rows || draft.multiplies_by_dots(op, hardware),
            stores_split: false,
            sparse,
            pixels: shared_pixels(program, op, hardware),
        };
        for (place, (name, value)) in program[op].args.values().enumerate() {
            let role = match (place, name) {
                (0, _) => Role::Input,
                (1, _) => Role::Weight,
                (_, "bias") => Role::Bias,
                (_, "input_scale") => Role::InputScale,
                (_, "weight_scale") => Role::WeightScale,
                (_, "A_data") => Role::Entries,
                (_, "A_indices") => Role::Columns,
                (_, "A_indptr") => Role::Pointers,
                _ => continue,
            };
            let decode = program.maker(value).filter(|&dequantize| {
                role == Role::Weight && matrix.by_rows && codes && decodes(draft, op, dequantize)
            });
            if let Some(dequantize) = decode {
                matrix.decode = Some(dequantize);
                let roles = [Role::Weight, Role::CodeScale, Role::CodeZero];
                let read = program[dequantize]
                    .operands()
                    .filter(|&v| !draft.is_whole(v));
                for (role, value) in roles.into_iter().zip(read) {
                    matrix.add(draft, loads, role, value);
                }
            } else if !draft.is_whole(value) {
                matrix.add(draft, loads, role, value);
            }
        }
        let last = |operand: &Operand| match operand.role {
            Role::Bias => 1,
            _ => 0,
        };
        matrix.operands.sort_by_key(last);
        Some(matrix)
    }

    fn add(&mut self, draft: &Draft, loads: &[Load], role: Role, value: ValueId) {
        self.operands.push(Operand {
            role,
            value,
            load: own_load(draft, loads, role, value),
            dims: self.follows(draft, role, value),
        });
    }

    /// What the dims of an operand follow.
    fn follows(&self, draft: &Draft, role: Role, value: ValueId) -> Vec<Along> {
        if matches!(role, Role::Entries | Role::Columns | Role::Pointers) {
            // Packed blocks, which no dim tells apart.
            return vec![];
        }
        let program = &draft.program;
        let rank = program.shape(value).len();
        let block = self.block(draft);
        let mut dims: Vec<Along> = match &program[self.op].kind {
            OpKind::Conv(conv) => {
                let [rows, columns] = [0, 1].map(|side| Along {
                    axis: Some(ROWS + side),
                    stride: conv.window.stride[side],
                    reach: conv.window.dilation[side] * (conv.window.size[side] - 1) + 1,
                    padding: conv.window.padding[side],
                    block: 1,
                });
                let [batch, features, channels] =
                    [BATCH, FEATURES, CHANNELS].map(|axis| Along::new(Some(axis)));
                let whole = Along::new(None);
                match role {
                    // The array adds the padding around a packed image itself.
                    Role::Input if self.pixels.is_some() && conv.window.size == STEM => {
                        vec![batch, whole, whole, channels]
                    }
                    Role::Input | Role::InputScale if conv.channels_last => {
                        vec![batch, rows, columns, channels]
                    }
                    Role::Input | Role::InputScale => vec![batch, channels, rows, columns],
                    Role::Bias => vec![features],
                    // A group's channels are never cut.
                    _ if conv.groups > 1 => {
                        let channels = Along {
                            stride: 0,
                            reach: program.shape(value)[1],
                            ..channels
                        };
                        vec![features, channels, whole, whole]
                    }
                    _ if conv.channels_last => vec![whole, whole, channels, features],
                    _ => vec![features, channels, whole, whole],
                }
            }
            OpKind::Gemm(gemm) => {
                let axes = matmul_axes(gemm, self.batch_dims(draft), role, rank);
                axes.into_iter().map(Along::new).collect()
            }
            _ => vec![],
        };
        let reduction = self.reduction(draft);
        if matches!(role, Role::InputScale | Role::WeightScale) {
            let mut scaled = dims.iter_mut().filter(|dim| dim.axis == Some(reduction));
            scaled.by_ref().for_each(|dim| dim.block = block);
        }
        let decode = self.decode.map(|op| &program[op].kind);
        if let (Role::CodeScale | Role::CodeZero, Some(OpKind::Dequantize(blocks))) = (role, decode)
        {
            for &dim in &blocks.dims {
                dims[dim].block = blocks.size.unwrap_or(1);
            }
        }
        dims
    }
    /// The batch dims of a matmul's result.
    fn batch_dims(&self, draft: &Draft) -> usize {
        let result = draft.program[self.op].results[0];
        draft.program.shape(result).len().saturating_sub(2)
    }
    /// The loop over what the product sums up, which is the innermost.
    pub fn reduction(&self, draft: &Draft) -> usize {
        match draft.program[self.op].kind {
            OpKind::Conv(_) => CHANNELS,
            _ => self.batch_dims(draft) + 2,
        }
    }

    /// The dim of the result that holds the features.
    pub fn features(&self, draft: &Draft) -> usize {
        let last = draft.program.shape(draft.program[self.op].results[0]).len() - 1;
        match draft.program[self.op].kind {
            OpKind::Conv(conv) if !conv.channels_last => 1,
            OpKind::Gemm(gemm) if gemm.result_swapped => last - 1,
            _ => last,
        }
    }

    /// The operand of this role.
    pub fn operand(&self, role: Role) -> Option<&Operand> {
        self.operands.iter().find(|operand| operand.role == role)
    }
    /// The ops the operands' own loads do, and the one the unit does with the
    /// product.
    pub fn taken(&self) -> impl Iterator<Item = OpId> + '_ {
        let loads = self
            .operands
            .iter()
            .filter_map(|operand| operand.load.as_ref());
        loads
            .flat_map(|load| load.ops.iter().copied())
            .chain(self.decode)
    }
    /// The ops the runs compute, in the order of their runs.
    pub fn computed(&self) -> Vec<OpId> {
        let beside = self.beside.concat();
        [&self.before, &beside, &vec![self.op], &self.behind]
            .into_iter()
            .flatten()
            .copied()
            .collect()
    }
    /// Whether an op is the product, or done with it or by its loads.
    pub fn does(&self, op: OpId) -> bool {
        op == self.op || self.taken().any(|taken| taken == op)
    }
    /// Whether a load is an operand's own and brings nothing to another op.
    pub fn reads_alone(&self, draft: &Draft, load: &Load) -> bool {
        let loads = self
            .operands
            .iter()
            .filter_map(|operand| operand.load.as_ref());
        let own = loads.into_iter().any(|own| own.value == load.value);
        let mut readers = draft.program.readers(load.value);
        own && !draft.returns(load.value) && readers.all(|op| self.does(op))
    }
    /// The operands that are inputs of the kernel.
    pub fn loaded<'a>(&'a self, draft: &'a Draft) -> impl Iterator<Item = &'a Operand> {
        let input = |operand: &&Operand| draft.program.maker(operand.source()).is_none();
        self.operands.iter().filter(input)
    }
    /// Whether the sparse unit has no room for the weight scales of a split.
    pub fn overfills_sparse_unit(&self, split: &Split, tile: &[i64], h: &Hardware) -> bool {
        let [_, _, features, _] = split.inner;
        let reduction = tile[tile.len() - 1] / h.array[0];
        self.sparse.is_some() && reduction * features > SPMM_SCALE_ROWS
    }
    /// Whether the array reads a partial sum again before it is written, while
    /// the sparse unit holds the results up.
    pub fn rereads_sums(&self, split: &Split, tile: &[i64], h: &Hardware) -> bool {
        let [x, y, features, _] = split.inner;
        let sums_again = tile[tile.len() - 1] > h.array[0];
        self.sparse.is_some() && sums_again && x * y * features < SPMM_SUM_STEPS
    }
    /// The unit that computes a tile of so many rows, None for dot products of
    /// the vector unit.
    pub fn unit(&self, draft: &Draft, rows: i64) -> Option<ProductUnit> {
        match draft.program[self.op].kind {
            OpKind::Gemm(_) if rows == 1 => self.one_row,
            _ => Some(ProductUnit::Array),
        }
    }

    /// Gives every operand, and all ops behind the product, a read of its own.
    /// Whether any was added.
    pub fn read_apart(&self, draft: &mut Draft) -> Result<bool, Refusal> {
        let before = draft.program.main().inputs.len();
        for (place, operand) in self.operands.iter().enumerate() {
            let mut others = self.operands[..place].iter();
            if !others.any(|other| other.source() == operand.source()) {
                continue;
            }
            let copy = draft.second(operand.value)?;
            let codes = [Role::CodeScale, Role::CodeZero].contains(&operand.role);
            let reader = self.decode.filter(|_| codes).unwrap_or(self.op);
            // One op may name a value twice: the earlier operand keeps it.
            let mut read: Vec<ValueId> = draft.program[reader].operands().collect();
            if let Some(at) = read.iter().rposition(|&v| v == operand.value) {
                read[at] = copy;
            }
            let mut read = read.into_iter().map(Arg::Value);
            let args = &mut draft.program[reader].args;
            args.replace_values(|| read.next().unwrap_or(Arg::None));
        }
        let front = draft.made_from(draft.program[self.op].operands().collect());
        let behind = linked(draft, self.op, &front);
        for value in in_order(draft, &front) {
            let reads = |op: &OpId| draft.program[*op].operands().any(|v| v == value);
            let readers: Vec<OpId> = behind.iter().copied().filter(reads).collect();
            if let Some((&first, others)) = readers.split_first() {
                let copy = draft.read_again(value, first)?;
                for &op in others {
                    draft.program[op]
                        .args
                        .rename(|v| if v == value { copy } else { v });
                }
            }
        }
        Ok(draft.program.main().inputs.len() > before)
    }

    /// The part of an operand that one step holds.
    pub fn tile(&self, draft: &Draft, operand: &Operand, plan: &Plan) -> Result<Tile, Refusal> {
        let shape = draft.program.shape(operand.value);
        let batch = shape.len() - 1;
        match operand.role {
            Role::Entries | Role::Columns => {
                let room = self.blocks(draft, plan)?.map_or(0, |b| b.count * b.entries);
                return Few::collect(vec![1; batch].into_iter().chain([room]).map(Dim::whole));
            }
            // One array of pointers for each slice of the reduction.
            Role::Pointers => {
                let reduction = self.reduction(draft);
                let rows = reduction - 2;
                let moving = |axis: usize, size: i64| Dim {
                    size,
                    loops: plan.loops_of(axis),
                    ..Dim::default()
                };
                let batch = (rows - batch..rows).map(|axis| moving(axis, 1));
                let own = [moving(reduction, 1), moving(rows, plan.tile[rows] + 1)];
                return Few::collect(batch.chain(own));
            }
            _ => {}
        }
        let part = |(dim, &length): (&Along, &i64)| match dim.axis {
            None => Dim::whole(length),
            Some(axis) => Dim {
                size: ceil((plan.tile[axis] - 1) * dim.stride + dim.reach, dim.block),
                loops: plan.loops_of(axis),
                ..Dim::default()
            },
        };
        Few::collect(operand.dims.iter().zip(shape).map(part))
    }

    /// The blocks of the sparse input that one step gathers.
    pub fn blocks(&self, draft: &Draft, plan: &Plan) -> Result<Option<Blocks>, Refusal> {
        let Some(sparse) = &self.sparse else {
            return Ok(None);
        };
        let reduction = self.reduction(draft);
        let axes = [reduction - 2, reduction];
        let whole = axes.map(|axis| plan.tile[axis] * plan.count(plan.loops_of(axis)));
        sparse
            .blocks(axes.map(|axis| plan.tile[axis]), whole)
            .map(Some)
    }

    /// The copy that brings one tile of an operand, and the tile as it lands.
    pub fn copy(
        &self,
        way: &Way,
        operand: &Operand,
        plan: &Plan,
    ) -> Result<(Moves, Tile), Refusal> {
        let program = &way.draft.program;
        let tile = self.tile(&way.draft, operand, plan)?;
        if operand.role == Role::Pointers {
            // Tiles share the pointer between them.
            let last = tile.len() - 1;
            let pitch = tile.iter().enumerate();
            let pitch = pitch.map(|(at, dim)| dim.size - i64::from(at == last));
            let moves = Moves {
                pitch: Some(Few::collect(pitch)?),
                ..Moves::default()
            };
            return Ok((moves, tile));
        }
        let shared = way.load(operand.value);
        let load = operand.load.as_ref().or(shared);
        let conv = matches!(program[self.op].kind, OpKind::Conv(_));
        let slides = conv && matches!(operand.role, Role::Input | Role::InputScale);
        if let Some(load) = load.filter(|_| slides) {
            let mut repeats = load.moves.repeat.iter().zip(tile.iter());
            if let Some((times, dim)) = repeats.find(|(&times, dim)| times > 1 && dim.size > 1) {
                let role = match operand.role {
                    Role::Input => "activation",
                    role => role.name(),
                };
                return Err(Refusal::unbuilt(format!(
                    "a tile of {} along a dim {}'s {role} repeats {times} times holds several repeats of one element; a load replicating them is not built",
                    dim.size,
                    program[self.op].name
                )));
            }
        }
        let (mut moves, mut tile) = match load {
            Some(load) => load.copy(way, &tile, plan)?,
            None => way.plain_copy(operand.value, &tile)?,
        };
        let factor = matches!(operand.role, Role::Input | Role::Weight) && !conv;
        if operand.load.is_some() || shared.is_none() || !factor {
            let source = program.shape(operand.source());
            let order = moves.order.filter(|_| operand.load.is_some());
            for (dim, part) in tile.iter_mut().enumerate() {
                let from = order.map_or(dim, |order| order[dim]);
                part.stretched = source[from] == 1 && plan.count(part.loops) > 1;
            }
        }
        if slides {
            let dims = || operand.dims.iter().enumerate();
            let pitch = dims().map(|(at, dim)| tile[at].size + dim.stride - dim.reach);
            moves.pitch = Some(Few::collect(pitch)?);
            let own = moves.pad;
            let ahead = |at: usize| own.map_or(0, |pad| pad.before[at]);
            let shape = program.shape(operand.value).iter().enumerate();
            let once = |(dim, &length): (usize, &i64)| {
                length / load.map_or(1, |load| load.moves.repeat[dim])
            };
            let shape = Few::collect(shape.map(once))?;
            moves.pad = Some(Pad {
                before: Few::collect(dims().map(|(at, dim)| dim.padding + ahead(at)))?,
                bounds: own.map_or(shape, |pad| pad.bounds),
                fill: self.fill(&way.draft, operand.role),
            });
        }
        Ok((moves, tile))
    }

    /// Refuses a load that moves an operand in a way its tiles are not built
    /// for.
    pub fn check_loads(&self, draft: &Draft, loads: &[Load]) -> Result<(), Refusal> {
        let conv = matches!(draft.program[self.op].kind, OpKind::Conv(_));
        for operand in self
            .operands
            .iter()
            .filter(|operand| operand.load.is_none())
        {
            let Some(load) = loads.iter().find(|load| load.value == operand.value) else {
                continue;
            };
            let moves = &load.moves;
            let straight = moves.copy.seen_as.is_none()
                && moves.copy.window.is_none()
                && moves.pieces.is_none();
            let (ok, built) = match operand.role {
                Role::Input | Role::Weight if !conv => (true, ""),
                Role::Input | Role::InputScale if conv => {
                    let own = self.fill(draft, operand.role);
                    let filled = moves.copy.pad.is_none_or(|pad| pad.fill == own);
                    (
                        straight && filled,
                        "a permute, a repeat or a pad of the conv's own fill",
                    )
                }
                Role::InputScale | Role::WeightScale => (straight, "a permute, a repeat or a pad"),
                _ => (false, "the swap of its last two dims"),
            };
            if !ok {
                let name = |v: ValueId| &draft.program.values[v].name;
                return Err(Refusal::unbuilt(format!(
                    "{} moves kernel input {} into the matrix op's {} operand; a load of that operand's tiles doing other than {built} is not built",
                    name(load.value),
                    name(load.input),
                    operand.role.name()
                )));
            }
        }
        Ok(())
    }

    /// The loops of the op, and what its operands and its result follow.
    pub fn loops(&self, draft: &Draft, loads: &[Load]) -> Start {
        let program = &draft.program;
        let op = &program[self.op];
        let shape = |v: ValueId| program.shape(v);
        let result = op.results[0];
        let factors: Vec<ValueId> = op.operands().take(2).collect();
        let (lengths, known) = match &op.kind {
            OpKind::Conv(conv) => {
                let (channels, features) = match conv.channels_last {
                    true => (
                        [BATCH, ROWS, COLUMNS, CHANNELS],
                        [BATCH, ROWS, COLUMNS, FEATURES],
                    ),
                    false => (
                        [BATCH, CHANNELS, ROWS, COLUMNS],
                        [BATCH, FEATURES, ROWS, COLUMNS],
                    ),
                };
                let mut lengths = vec![0; CHANNELS + 1];
                let sizes = [(factors[0], channels), (result, features)];
                for (value, axes) in sizes {
                    axes.iter()
                        .zip(shape(value))
                        .for_each(|(&axis, &n)| lengths[axis] = n);
                }
                (
                    lengths,
                    sizes
                        .map(|(v, axes)| (v, axes.map(Entry::Loop).to_vec()))
                        .to_vec(),
                )
            }
            kind => {
                let batch = self.batch_dims(draft);
                let follow = |v: ValueId, role: Option<Role>| {
                    let rank = shape(v).len();
                    let axes = match (kind, role) {
                        (OpKind::Gemm(gemm), Some(role)) => matmul_axes(gemm, batch, role, rank),
                        (OpKind::Gemm(gemm), None) => {
                            line_up(batch, [batch, batch + 1], gemm.result_swapped, rank)
                        }
                        _ => vec![],
                    };
                    let entry = |axis: Option<usize>| axis.map_or(Entry::Whole, Entry::Loop);
                    (v, axes.into_iter().map(entry).collect::<Vec<_>>())
                };
                let known = vec![
                    follow(factors[0], Some(Role::Input)),
                    follow(factors[1], Some(Role::Weight)),
                    follow(result, None),
                ];
                let mut lengths = vec![1; batch + 3];
                // The result names the length of every loop it has.
                for (value, entries) in &known {
                    for (entry, &n) in entries.iter().zip(shape(*value)) {
                        entry.axis().into_iter().for_each(|axis| lengths[axis] = n);
                    }
                }
                (lengths, known)
            }
        };
        let own = |op: &OpId| self.taken().any(|other| other == *op);
        let moved = loads.iter().flat_map(|load| load.ops.iter().copied());
        let done = moved
            .filter(|op| !own(op))
            .chain(self.decode)
            .chain([self.op]);
        Start {
            lengths,
            known,
            done: done.collect(),
            product: Some((self.op, self.taken().collect())),
        }
    }

    /// Sorts the other ops by where they run.
    pub fn take_sides(&mut self, draft: &Draft, space: &Space, loads: &[Load]) {
        let program = &draft.program;
        // The loops may have given a load an input of its own.
        for load in self.operands.iter_mut().filter_map(|o| o.load.as_mut()) {
            load.input = program.source(load.ops[0]).unwrap_or(load.input);
        }
        let front = draft.made_from(program[self.op].operands().collect());
        let computed = |op: &OpId| {
            !self.taken().any(|other| other == *op)
                && !loads.iter().any(|load| load.ops.contains(op))
        };
        let made = |op: &OpId| program[*op].results.iter().any(|v| front.contains(v));
        let linked = linked(draft, self.op, &front);
        let ops = || {
            let order = program.main().order.iter().copied();
            order.filter(|&op| op != self.op && computed(&op))
        };
        let before: Vec<OpId> = ops().filter(made).collect();
        let (mut behind, others): (Vec<OpId>, Vec<OpId>) = ops()
            .filter(|op| !made(op))
            .partition(|op| linked.contains(op));
        let reduction = space.lengths.len() - 1;
        let mut groups: Vec<Vec<OpId>> = vec![];
        for op in others {
            let shares = |other: &OpId| {
                touched(draft, *other).any(|value| touched(draft, op).any(|v| v == value))
            };
            let (joined, apart): (Vec<_>, Vec<_>) = groups
                .into_iter()
                .partition(|group| group.iter().any(shares));
            groups = apart;
            let mut group = joined.concat();
            group.push(op);
            group.sort_by_key(|&op| program.place(op));
            groups.push(group);
        }
        let reduces = |group: &Vec<OpId>| {
            let mut values = group.iter().flat_map(|&op| touched(draft, op));
            values.any(|v| {
                let entries = space.of(v).unwrap_or_default();
                entries.iter().any(|entry| entry.axis() == Some(reduction))
            })
        };
        let (beside, apart): (Vec<_>, Vec<_>) = groups.into_iter().partition(reduces);
        behind.extend(apart.concat());
        behind.sort_by_key(|&op| program.place(op));
        (self.before, self.beside, self.behind) = (before, beside, behind);
    }

    /// Refuses a conv on a computed value whose edge would have to be padded.
    pub fn check_window(&self, draft: &Draft) -> Result<(), Refusal> {
        let OpKind::Conv(conv) = draft.program[self.op].kind else {
            return Ok(());
        };
        let [height, width] = conv.window.size;
        let [rows, columns] = conv.window.padding;
        let mut value = self.operands[0].value;
        // What a load brings is no computed value.
        while let Some(op) = draft.program.maker(value) {
            let program = &draft.program;
            let moved = program.moves_data(op) || program.is_view(op) || program.is_broadcast(op);
            match program.source(op).filter(|_| moved) {
                Some(source) => value = source,
                None if (height, width, rows, columns) == (1, 1, 0, 0) => return Ok(()),
                None => {
                    return Err(Refusal::unbuilt(format!(
                        "{} reads an input the kernel computes through a {height}x{width} window with padding ({rows}, {columns}): a prologue writing the input's halo and its fill is not built",
                        program[self.op].name
                    )))
                }
            }
        }
        Ok(())
    }

    /// Refuses ops beside the product on a tile that is not the plain operand.
    pub fn check_beside(&self, draft: &Draft, space: &Space) -> Result<(), Refusal> {
        let program = &draft.program;
        for group in &self.beside {
            for &op in group {
                for value in program[op].operands() {
                    for operand in &self.operands {
                        if !draft.made_from(vec![operand.source()]).contains(&value) {
                            continue;
                        }
                        let how = match (&operand.load, &program[self.op].kind) {
                            (Some(load), _) => {
                                let swapped = !load.moves.order.is_sorted();
                                let repeated = load.moves.repeat.iter().any(|&times| times > 1);
                                let how = match (swapped, repeated) {
                                    (true, true) => "transposed and repeated",
                                    (true, false) => "transposed",
                                    _ => "repeated",
                                };
                                let on = match operand.role {
                                    Role::Input => "activation".to_owned(),
                                    Role::Weight => "weight".to_owned(),
                                    role => format!("{} operand", role.name()),
                                };
                                format!("its {on}, loaded {how}")
                            }
                            (None, OpKind::Conv(conv)) if operand.role == Role::Input => {
                                match gap(conv, program.shape(value), space) {
                                    Some(gap) => format!("a conv's input, whose tiles do not cover each element once along its {gap}"),
                                    None => continue,
                                }
                            }
                            _ => continue,
                        };
                        return Err(Refusal::unbuilt(format!(
                            "{} runs beside the matrix op on {how}: not a plain tile (fusion README, Ops beside a matrix op)",
                            program[group[0]].name
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// What a conv's operand holds in the padding: 0, as its code when it is
    /// coded, and 1 for a scale.
    pub fn fill(&self, draft: &Draft, role: Role) -> f64 {
        if role == Role::InputScale {
            return 1.;
        }
        let program = &draft.program;
        let code = program[self.op].args.get("input_code").id();
        let Some(Source::Constant { entries }) = code.map(|v| &program.values[v].source) else {
            return 0.;
        };
        let nearest = entries.iter().enumerate().reduce(|best, entry| {
            if entry.1.abs() < best.1.abs() {
                entry
            } else {
                best
            }
        });
        nearest.map_or(0., |(code, _)| code as f64)
    }

    /// The elements of the reduction that share a scale.
    pub fn block(&self, draft: &Draft) -> i64 {
        let block = match &draft.program[self.op].kind {
            OpKind::Gemm(gemm) => gemm.block,
            OpKind::Conv(conv) => conv.block,
            _ => None,
        };
        block.unwrap_or(1)
    }

    /// Refuses scales that cover a part of a block.
    pub fn check_blocks(&self, draft: &Draft, space: &Space) -> Result<(), Refusal> {
        let (reduction, block) = (space.lengths[space.lengths.len() - 1], self.block(draft));
        if reduction % block == 0 {
            return Ok(());
        }
        let op = &draft.program[self.op];
        let what = match op.kind {
            OpKind::Conv(_) => "conv",
            _ => "GEMM",
        };
        Err(Refusal::invalid(format!(
            "{}: an MX {what} over a reduction of {reduction}, not a whole number of its {block}-element blocks: a scale covering a partial block is not built",
            op.name
        )))
    }

    /// Finds the batch dim whose elements share a tile of an operand while an
    /// input beside the product is the same for all of them.
    pub fn find_split_batch(&mut self, draft: &Draft, space: &Space) {
        let program = &draft.program;
        if matches!(program[self.op].kind, OpKind::Conv(_)) {
            return;
        }
        let rows = space.lengths.len() - 3;
        let follows = |v: ValueId, axis: usize| {
            let entries = space.of(v).unwrap_or_default();
            let mut dims = entries.iter().zip(program.shape(v));
            dims.any(|(entry, &length)| length > 1 && entry.axis() == Some(axis))
        };
        let shared = |axis: usize| {
            let mut inputs = program.main().inputs.iter().filter(|&&v| {
                !self.operands.iter().any(|operand| operand.source() == v) && follows(v, rows)
            });
            inputs.any(|&v| !follows(v, axis))
        };
        let loads = self
            .operands
            .iter()
            .filter_map(|operand| operand.load.as_ref());
        self.split_batch = loads.into_iter().find_map(|load| {
            let missing = (rows + 2).checked_sub(load.moves.repeat.len())?;
            let mut repeats = load.moves.repeat.iter().enumerate();
            repeats.find_map(|(dim, &times)| {
                let axis = dim + missing;
                (axis < rows && times > 1 && shared(axis)).then_some((axis, times))
            })
        });
    }

    /// Whether the output writer could store what a permute behind the product
    /// makes: it swaps the rows and the heads of `[.., R, H, D]`.
    pub fn splits_heads(&self, draft: &Draft, hardware: &Hardware) -> bool {
        let program = &draft.program;
        let gemm = matches!(program[self.op].kind, OpKind::Gemm(_));
        gemm && self.behind.iter().any(|&op| {
            let (OpKind::Permute { order }, Some(source)) = (&program[op].kind, program.source(op))
            else {
                return false;
            };
            swaps_heads(order, program.shape(source), hardware)
        })
    }

    /// The nests over a tile, whose other loops all step one element: each
    /// order of the loops that step, with the reduction innermost, as the
    /// array may take them, or the one the grid takes. For the array each is
    /// also there with a batch dim split, where one may be.
    pub fn nests(
        &self,
        draft: &Draft,
        lengths: &[i64],
        tile: &[i64],
    ) -> Result<Vec<Nest>, Refusal> {
        let steps = |axis: usize| ceil(lengths[axis], tile[axis]);
        let conv = matches!(draft.program[self.op].kind, OpKind::Conv(_));
        let reduction = self.reduction(draft);
        let batch = if conv { 1 } else { reduction - 2 };
        // The nest without a mapping, and the order the mapper counts in.
        let (slots, counted) = match conv {
            true => (vec![FEATURES, ROWS, COLUMNS], vec![COLUMNS, ROWS, FEATURES]),
            false => (vec![batch, batch + 1], vec![batch, batch + 1]),
        };
        let stepping: Vec<usize> = counted
            .into_iter()
            .filter(|&axis| steps(axis) > 1)
            .collect();
        let mapped = self.is_mapped(draft, lengths);
        let outer_first: Vec<Vec<usize>> = match mapped {
            true => {
                let ordered = |places: Vec<usize>| {
                    let mut axes = stepping.clone();
                    for (&axis, place) in stepping.iter().zip(places) {
                        axes[stepping.len() - 1 - place] = axis;
                    }
                    axes
                };
                let orders = permutations(stepping.len()).into_iter();
                orders.map(ordered).collect()
            }
            false => {
                let moving = slots.iter().copied().filter(|&axis| steps(axis) > 1);
                vec![moving.collect()]
            }
        };
        let mut nests = vec![];
        for order in outer_first {
            let mut order = order.into_iter();
            let cut = slots.iter().map(|&axis| match steps(axis) {
                1 => axis,
                _ => order.next().unwrap_or(axis),
            });
            let axes = (0..batch).chain(cut).chain([reduction]);
            let nest: Nest = Few::collect(axes.map(|axis| Loop {
                axis,
                steps: steps(axis),
            }))?;
            nests.push(nest);
            if let Some((axis, inner)) = self.split_batch.filter(|_| mapped) {
                let mut nest = nest;
                nest[axis].steps /= inner;
                let last = nest.len() - 1;
                nest.push(nest[last])?;
                nest[last] = Loop { axis, steps: inner };
                nests.push(nest);
            }
        }
        Ok(nests)
    }

    /// Whether the search tries a tile with a batch dim split: rows alone step.
    pub fn tries_split_batch(&self, draft: &Draft, lengths: &[i64], tile: &[i64]) -> bool {
        let rows = self.reduction(draft) - 2;
        (rows..lengths.len()).all(|axis| (tile[axis] < lengths[axis]) == (axis == rows))
    }

    /// Whether the array's own loops are searched too, not only the grid.
    pub fn is_mapped(&self, draft: &Draft, lengths: &[i64]) -> bool {
        match draft.program[self.op].kind {
            OpKind::Conv(conv) => conv.groups == 1 && lengths[CHANNELS] != 3,
            _ => !self.by_rows,
        }
    }

    /// Which tiles are tried. Each batch dim is stepped one element at a time.
    pub fn limits(
        &self,
        draft: &Draft,
        space: &Space,
        mut multiples: Vec<i64>,
        hardware: &Hardware,
    ) -> Result<Limits, Refusal> {
        let [array_rows, array_columns] = hardware.array;
        let mut largest = space.lengths.clone();
        let last = largest.len() - 1;
        let widen = |multiple: &mut i64, by: i64| *multiple = lcm(*multiple, by);
        let mapped = self.is_mapped(draft, &space.lengths);
        if mapped {
            widen(&mut multiples[last], lcm(array_rows, self.block(draft)));
        }
        if let OpKind::Conv(conv) = draft.program[self.op].kind {
            largest[BATCH] = 1;
            widen(&mut multiples[FEATURES], array_columns);
            if mapped {
                return Ok(Limits {
                    axes: vec![COLUMNS, ROWS, FEATURES, CHANNELS],
                    multiples,
                    largest,
                    whole_from: vec![None],
                });
            }
            let mut whole_from = vec![Some(0), Some(2)];
            if conv.groups == 1 {
                whole_from.push(Some(3));
                if let Some(pixels) = self.pixels {
                    let lengths = &space.lengths;
                    replicate(
                        &conv,
                        pixels,
                        lengths,
                        hardware,
                        &mut multiples,
                        &mut largest,
                    );
                }
            }
            return Ok(Limits {
                axes: vec![ROWS, COLUMNS, FEATURES, CHANNELS],
                multiples,
                largest,
                whole_from,
            });
        }
        let (rows, features) = (last - 2, last - 1);
        largest[..rows].fill(1);
        if let Some(sparse) = &self.sparse {
            let (cut, block) = sparse.cut([rows, last].map(|axis| space.lengths[axis]));
            for (axis, size) in [rows, last].into_iter().zip(cut) {
                if let Some(size) = size {
                    largest[axis] = size;
                    widen(&mut multiples[axis], size);
                }
            }
            if mapped {
                widen(&mut multiples[rows], block);
            }
        }
        let axes = if mapped {
            widen(&mut multiples[features], array_columns);
            vec![rows, features, last]
        } else {
            largest[rows] = 1;
            widen(&mut multiples[features], hardware.lanes);
            widen(&mut multiples[last], lcm(hardware.lanes, self.block(draft)));
            if self.one_row.is_some() {
                widen(&mut multiples[last], hardware.matrix_vector_lanes);
            }
            vec![rows, last, features]
        };
        Ok(Limits {
            axes,
            multiples,
            largest,
            whole_from: vec![None],
        })
    }
}

impl Draft {
    /// The matmul or conv of the kernel, if it has one.
    fn product(&self) -> Option<OpId> {
        let product =
            |op: &OpId| matches!(self.program[*op].kind, OpKind::Gemm(_) | OpKind::Conv(_));
        self.program.main().order.iter().copied().find(product)
    }
    /// Whether a product reads an operand as codes.
    fn multiplies_codes(&self, op: OpId) -> bool {
        let mut factors = self.program[op].operands().take(2);
        factors.any(|v| {
            let value = &self.program.values[v];
            value.stored_as.name() != value.computed_as.name()
        })
    }
    /// Whether the vector unit computes a product, as dot products: the array
    /// does not take its floats.
    fn multiplies_by_dots(&self, op: OpId, hardware: &Hardware) -> bool {
        let mut factors = self.program[op].operands().take(2);
        let taken =
            |v: ValueId| hardware.matrix_takes(self.program.values[v].computed_as.name(), false);
        !self.multiplies_codes(op) && !factors.all(taken)
    }

    /// Swaps the weight of a matmul that the vector unit computes: a dot
    /// product fetches dense vectors, so the elements a feature sums lie next
    /// to each other.
    pub fn turn_weight(&mut self, hardware: &Hardware) {
        let Some(op) = self.product() else { return };
        let OpKind::Gemm(gemm) = self.program[op].kind else {
            return;
        };
        if gemm.weight_swapped || !self.multiplies_by_dots(op, hardware) {
            return;
        }
        let (weight, target) = match gemm.linear {
            true => ("weight", "quantized_ops.linear.default"),
            false => ("other", "quantized_ops.matmul.default"),
        };
        let Some(value) = self.program[op].args.get(weight).id() else {
            return;
        };
        let turned = self.swapped(value, op);
        let product = &mut self.program[op];
        product.target = target.into();
        product.args.set(weight, Arg::Value(turned));
        product.args.name("layout", Arg::Text("xc,kc->xk".into()));
        product.kind = OpKind::Gemm(Gemm {
            weight_swapped: true,
            ..gemm
        });
        self.permute_before_views();
    }
}

/// The loops that the dims of a matmul's operand follow, `batch` batch loops
/// in front of rows, features and reduction.
fn matmul_axes(gemm: &Gemm, batch: usize, role: Role, rank: usize) -> Vec<Option<usize>> {
    let (rows, features, reduction) = (batch, batch + 1, batch + 2);
    match role {
        Role::Input | Role::InputScale => {
            line_up(batch, [rows, reduction], gemm.input_swapped, rank)
        }
        Role::Bias => (1..=rank)
            .map(|dim| (dim == rank).then_some(features))
            .collect(),
        _ => line_up(batch, [reduction, features], gemm.weight_swapped, rank),
    }
}
/// Batch loops and these two behind them, lined up with so many dims from the
/// last.
fn line_up(
    batch: usize,
    [outer, inner]: [usize; 2],
    swapped: bool,
    rank: usize,
) -> Vec<Option<usize>> {
    let last = if swapped {
        [inner, outer]
    } else {
        [outer, inner]
    };
    let axes: Vec<usize> = (0..batch).chain(last).collect();
    let from = |dim: usize| Some(axes[(dim + axes.len()).checked_sub(rank)?]);
    (0..rank).map(from).collect()
}

/// Whether the whole op multiplies one row.
fn is_row(draft: &Draft, op: OpId) -> bool {
    let program = &draft.program;
    let (OpKind::Gemm(gemm), Some(input)) = (&program[op].kind, program.source(op)) else {
        return false;
    };
    let shape = program.shape(input);
    let last = shape.len() - 1;
    if gemm.linear {
        let reduction = last - usize::from(gemm.input_swapped && last > 0);
        let mut others = (0..=last).filter(|&dim| dim != reduction);
        return others.all(|dim| shape[dim] == 1);
    }
    last > 0 && shape[if gemm.input_swapped { last } else { last - 1 }] == 1
}

/// Whether the matrix-vector unit decodes a weight as this dequantize does:
/// with one scale per block of output features.
fn decodes(draft: &Draft, op: OpId, dequantize: OpId) -> bool {
    let program = &draft.program;
    let (OpKind::Gemm(gemm), OpKind::Dequantize(blocks)) =
        (&program[op].kind, &program[dequantize].kind)
    else {
        return false;
    };
    let rank = program.shape(program[dequantize].results[0]).len();
    let features = rank - if gemm.weight_swapped { 2 } else { 1 };
    blocks.size.is_some() && blocks.dims == [features]
}

/// The swap and repeats of a kernel input that an operand's own load does.
fn own_load(draft: &Draft, loads: &[Load], role: Role, value: ValueId) -> Option<Load> {
    if role == Role::Bias {
        return None;
    }
    let mut loads = loads.iter().filter(|load| load.value == value);
    if let Some(load) = loads.find(|load| role != Role::Input && load.repeats()) {
        return Some(load.clone());
    }
    let program = &draft.program;
    let op = program.maker(value)?;
    let input = program.source(op)?;
    let OpKind::Permute { order } = &program[op].kind else {
        return None;
    };
    let swaps = *order == swap(order.len());
    if !swaps || program.maker(input).is_some() || draft.is_whole(input) {
        return None;
    }
    Some(Load {
        input,
        value,
        ops: vec![op],
        views: vec![],
        moves: Combined {
            order: Few::collect(order.iter().copied()).ok()?,
            repeat: Few::collect(order.iter().map(|_| 1)).ok()?,
            ..Combined::default()
        },
    })
}

/// The values an op reads and makes, but those every tile reads whole.
fn touched(draft: &Draft, op: OpId) -> impl Iterator<Item = ValueId> + '_ {
    let op = &draft.program[op];
    let made = op.results.iter().copied();
    op.operands().chain(made).filter(|&v| !draft.is_whole(v))
}

/// The ops linked to what an op makes by values, none of which is in `front`.
fn linked(draft: &Draft, op: OpId, front: &[ValueId]) -> Vec<OpId> {
    let program = &draft.program;
    let mut values = program[op].results.clone();
    let mut linked = vec![];
    loop {
        let before = linked.len();
        for &other in &program.main().order {
            let fresh = other != op && !linked.contains(&other);
            if fresh && touched(draft, other).any(|v| values.contains(&v)) {
                linked.push(other);
                values.extend(touched(draft, other).filter(|v| !front.contains(v)));
            }
        }
        if linked.len() == before {
            break;
        }
    }
    linked.sort_by_key(|&op| program.place(op));
    linked
}

/// Values in the order the kernel takes and makes them.
fn in_order(draft: &Draft, values: &[ValueId]) -> Vec<ValueId> {
    let program = &draft.program;
    let made = program
        .main()
        .order
        .iter()
        .flat_map(|&op| &program[op].results);
    let all = program.main().inputs.iter().chain(made).copied();
    all.filter(|&v| values.contains(&v) && !draft.is_whole(v))
        .collect()
}

/// Why the windows of a conv do not read each element of its input once.
fn gap(conv: &Conv, input: &[i64], space: &Space) -> Option<String> {
    let first = if conv.channels_last { 1 } else { 2 };
    let window = &conv.window;
    ["rows", "columns"]
        .into_iter()
        .enumerate()
        .find_map(|(i, side)| {
            let [size, stride, padding, dilation] = [
                window.size[i],
                window.stride[i],
                window.padding[i],
                window.dilation[i],
            ];
            let (windows, elements) = (space.lengths[ROWS + i], input[first + i]);
            let why = if padding > 0 {
                format!("a padding of {padding}")
            } else if size > 1 && dilation > 1 {
                format!("a window dilated by {dilation}")
            } else if size > stride {
                format!("a window of {size} over a stride of {stride}")
            } else if size < stride {
                format!("a window of {size} under a stride of {stride}")
            } else if windows * stride != elements {
                format!("{windows} windows of {size} over {elements} elements")
            } else {
                return None;
            };
            Some(format!("{side}: {why}"))
        })
}

/// The windows of the convs on three channels whose filter the array repeats.
const STEM: [i64; 2] = [7, 7];
const PATCH: [i64; 2] = [16, 16];

/// How many pixels share a row of the image's tile, for a conv on three
/// channels whose filter the array repeats.
fn shared_pixels(program: &Program, op: OpId, hardware: &Hardware) -> Option<i64> {
    let OpKind::Conv(conv) = &program[op].kind else {
        return None;
    };
    let image = program.shape(program[op].operands().next()?);
    let repeats = conv.channels_last
        && conv.groups == 1
        && image[3] == 3
        && matches!(conv.window.size, STEM | PATCH);
    repeats.then(|| (hardware.array[0] / 4).clamp(1, 8))
}

/// Why the array does not repeat the filter of a stem or patch conv on three
/// channels, for one it does not.
pub fn unrepeated(program: &Program, op: OpId, hardware: &Hardware) -> Option<String> {
    const BUFFER: &str = "(RTL src/matrix_unit/InputController.h)";
    const TILING: &str = "(toolchain/Tiling.cc get_conv2d_tiling)";
    let OpKind::Conv(conv) = &program[op].kind else {
        return None;
    };
    let image = program.shape(program[op].operands().next()?);
    let window = &conv.window;
    let channels = image[if conv.channels_last { 3 } else { 1 }];
    if channels != 3 || conv.groups > 1 || !matches!(window.size, STEM | PATCH) {
        return None;
    }
    let ([height, width], [rows, columns]) = (window.size, hardware.array);
    let filter = format!("repeats a {height}x{width} filter on three channels");
    let Some(pixels) = shared_pixels(program, op, hardware) else {
        return Some(format!(
            "{filter} over an image that has its channels first {BUFFER}"
        ));
    };
    let result = program.shape(program[op].results[0]);
    let (outputs, features) = (&result[1..3], result[3]);
    let stem = window.size == STEM;
    let proven = match stem {
        true => window.padding == [3; 2],
        false => (window.stride, window.padding) == (PATCH, [0; 2]),
    };
    if !proven {
        return Some(format!(
            "{filter} with stride {:?} and padding {:?}, and the matrix unit repeats a 7x7 one with a padding of 3 and a 16x16 one on patches {BUFFER}",
            window.stride, window.padding
        ));
    }
    if image[2] % pixels != 0 {
        return Some(format!(
            "{filter} over rows of {} pixels, no multiple of the {pixels} that share a buffer row {BUFFER}",
            image[2]
        ));
    }
    if ![4, 8, 16, 32, 64].contains(&rows) || columns.count_ones() != 1 {
        return Some(format!(
            "{filter} on an array of {rows}x{columns}, for which the toolchain has no tiling {TILING}"
        ));
    }
    if features % lcm(32, columns) != 0 {
        return Some(format!(
            "{filter} for {features} features, and the toolchain's tiling takes whole blocks of {} {TILING}",
            lcm(32, columns)
        ));
    }
    if stem && outputs.iter().any(|n| n % 16 != 0) {
        return Some(format!(
            "{filter} for {outputs:?} outputs, and the toolchain's tiling takes multiples of 16 {TILING}"
        ));
    }
    if !stem && (hardware.input_rows == 0 || hardware.accum_rows == 0) {
        return Some(format!(
            "{filter}, whose tiles the matrix unit's input and accumulation buffers bound, and the config gives input_buffer_size={}, accum_buffer_size={}",
            hardware.input_rows, hardware.accum_rows
        ));
    }
    None
}

/// The tiles of a conv on three channels whose filter the array repeats.
fn replicate(
    conv: &Conv,
    pixels: i64,
    lengths: &[i64],
    hardware: &Hardware,
    multiples: &mut [i64],
    largest: &mut [i64],
) {
    multiples[FEATURES] = lcm(multiples[FEATURES], lcm(32, hardware.array[1]));
    if conv.window.size == STEM {
        for side in [ROWS, COLUMNS] {
            multiples[side] = lcm(multiples[side], lengths[side]);
        }
        return;
    }
    // The array's buffers hold two rows of outputs, or halves of them.
    let line = 2 * conv.window.stride[1] / pixels;
    let held = (hardware.input_rows / line).min(hardware.accum_rows / 4);
    let mut columns = lengths[COLUMNS];
    while columns > held && columns % 2 == 0 {
        columns /= 2;
    }
    if columns > held {
        largest[COLUMNS] = held;
    }
}
