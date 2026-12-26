//! The ways to plan a kernel, up to five: what they have in common is worked
//! out once, and each then plans any tile of the kernel.
pub mod answer;
pub mod attention;
pub mod buffers;
pub mod loops;
pub mod mapping;
pub mod matrix;
pub mod moves;
pub mod passes;
pub mod rewrites;
pub mod rounds;
pub mod search;
pub mod sparse;
pub mod spelling;
pub mod units;
use crate::backend::voyager::hardware::{ceil, Hardware, NUM_COUNTERS};
use crate::backend::voyager::program::{Kernel, OpId, OpKind, Pool, Program, ValueId};
use crate::backend::voyager::refusal::Refusal;
use crate::codegen::plan::{Dim, Few, Loop, Name, Plan, Stem};
use crate::codegen::plan::{Steps, Tile};
use buffers::{Keeper, Storage};
use loops::{anchor, Entry, Follower, Inside, Limits, Space, Start, Tiling};
use matrix::Matrix;
use moves::Load;
use passes::{Assembler, Assembly, Links};
use pyo3::prelude::*;
pub use search::{search, Answer, Options};
use sparse::Packer;
use std::cell::Cell;

/// The ops the vector unit runs as programs of its whole pipeline.
pub const EXPANDED_OPS: [&str; 6] = [
    "softmax",
    "_softmax",
    "log_softmax",
    "_log_softmax",
    "layer_norm",
    "rms_norm",
];
/// The reductions the vector unit's reducer computes.
pub const REDUCER_OPS: [&str; 3] = ["sum", "mean", "amax"];

/// One way to plan a kernel: its program with the moves put into copies, and
/// what each value follows.
#[derive(Clone, Debug)]
pub struct Way {
    pub draft: rewrites::Draft,
    pub loads: Vec<Load>,
    pub space: Space,
    pub limits: Limits,
    pub links: Links,
    /// The pool that opens the kernel.
    pub pool: Option<Pool>,
    pub matrix: Option<Matrix>,
    pub packer: Option<Packer>,
    /// An op that multiplies by a constant takes no stage from others: it goes
    /// into the input scale or behind an activation.
    pub spares_stages: bool,
    /// What a fold leaves goes on through the stages in the same pass.
    pub goes_round: bool,
}

/// The working lists of one tile's plan, kept from tile to tile.
#[derive(Default)]
pub struct Bench {
    /// By value: the part of it one step holds.
    tiles: Vec<Result<Tile, Refusal>>,
    runs: Assembly,
    storage: Storage,
}

/// The pool that opens a kernel, which then loops over the pool's result.
fn opening_pool(program: &Program) -> Option<Pool> {
    match program[*program.main().order.first()?].kind {
        OpKind::Pool(pool) => Some(pool),
        _ => None,
    }
}

impl Way {
    /// With `split`, a cat in front of the results is not built: its pieces
    /// are computed and stored one by one. Whether that was done is returned.
    pub fn new(kernel: &Kernel, hardware: &Hardware, split: bool) -> Result<(Self, bool), Refusal> {
        let mut draft = rewrites::Draft::new(kernel);
        if split {
            draft.swap_block_quantizes();
        }
        draft.gather_reduced_dims();
        units::check_repeats(&draft, hardware.lanes)?;
        let mut cut = false;
        let mut lengths = None;
        if draft.cats() > 0 {
            draft.move_before_cats();
            // The loops are those of the kernel before its cat is cut.
            if split && draft.cats() == 1 {
                let whole = anchor(&draft)?;
                draft.anchors = vec![whole];
                lengths = Some(draft.program.shape(whole).to_vec());
                if let Some(pieces) = draft.cut_at_cat()? {
                    draft = pieces;
                    cut = true;
                }
            }
        }
        draft.permute_results();
        draft.store_permutes();
        draft.share_padded_rows();
        draft.load_fronts_apart(hardware.lanes);
        draft.pad_own_views();
        draft.pad_before_views();
        draft.slice_shared_inputs();
        draft.turn_weight(hardware);
        let mut loads = draft.loads()?;
        let mut matrix = Matrix::new(&draft, &loads, kernel, hardware);
        if let Some(first) = &matrix {
            if first.read_apart(&mut draft)? {
                loads = draft.loads()?;
                matrix = Matrix::new(&draft, &loads, kernel, hardware);
            }
        }
        let mut loaded: Vec<OpId> = loads.iter().flat_map(|load| load.ops.clone()).collect();
        if let Some(matrix) = &matrix {
            loaded.extend(matrix.taken());
            loads.retain(|load| !matrix.reads_alone(&draft, load));
            matrix.check_loads(&draft, &loads)?;
        }
        let packer = Packer::new(&draft, kernel)?;
        if let Some(packer) = &packer {
            draft.anchors = vec![packer.source];
        }
        let pool = opening_pool(&kernel.program);
        let pool = pool.filter(|_| matrix.is_none() && packer.is_none());
        if pool.is_some() && !loads.is_empty() {
            return Err(Refusal::unbuilt(
                "a data move on an input of a kernel a pool opens; its load is not built",
            ));
        }
        units::check_reads(&draft, &loaded, hardware)?;
        let start = match (pool, &matrix) {
            (Some(pool), _) => pool_loops(&draft, &pool),
            (None, Some(matrix)) => matrix.loops(&draft, &loads),
            (None, None) => {
                if draft.anchors.is_empty() {
                    draft.anchors = vec![anchor(&draft)?];
                }
                let own = || draft.program.shape(draft.anchors[0]).to_vec();
                let lengths = lengths.unwrap_or_else(own);
                let by_place = (0..lengths.len()).map(Entry::Loop).collect::<Vec<_>>();
                let anchors = draft.anchors.iter();
                Start {
                    known: anchors.map(|&v| (v, by_place.clone())).collect(),
                    lengths,
                    done: vec![],
                    product: None,
                }
            }
        };
        let mut space = Follower::follow(&mut draft, start, &loads)?;
        let lanes = hardware.lanes;
        let limits = match (pool, &mut matrix) {
            (Some(pool), _) => Limits::of_pool(&draft, &space, &pool, lanes),
            (None, Some(matrix)) => {
                matrix.take_sides(&draft, &space, &loads);
                matrix.check_window(&draft)?;
                matrix.check_beside(&draft, &space)?;
                matrix.check_blocks(&draft, &space)?;
                matrix.find_split_batch(&draft, &space);
                let multiples = space.multiples(&draft, &loads);
                matrix.limits(&draft, &space, multiples, hardware)?
            }
            (None, None) => match &packer {
                Some(packer) => {
                    space.keep_rows_whole(&draft, packer.source);
                    packer.limits(&space)
                }
                None => Limits::of_vector(&draft, &space, &loads, lanes),
            },
        };
        if matrix.is_none() {
            units::check_permutes(&draft, &loaded, hardware)?;
        }
        check_counters(&draft, &loads, matrix.as_ref())?;
        units::check_blocks(&draft, hardware)?;
        let links = Links::new(&draft, &loads, matrix.as_ref());
        let way = Self {
            draft,
            loads,
            space,
            limits,
            links,
            pool,
            matrix,
            packer,
            spares_stages: false,
            goes_round: false,
        };
        Ok((way, cut))
    }

    /// Whether the array runs the tiles, each split again by loops of its own.
    fn is_mapped(&self) -> bool {
        let matrix = self.matrix.as_ref();
        matrix.is_some_and(|matrix| matrix.is_mapped(&self.draft, &self.space.lengths))
    }

    /// A tile with every nest over it; without a product, the one that steps
    /// the loops as they are listed.
    fn tilings_of(&self, sizes: &[i64]) -> Result<Vec<Tiling>, Refusal> {
        let lengths = &self.space.lengths;
        let tile = Few::collect(sizes.iter().copied())?;
        let listed = || {
            Few::collect(self.limits.axes.iter().map(|&axis| Loop {
                axis,
                steps: ceil(lengths[axis], sizes[axis]),
            }))
        };
        let nests = match &self.matrix {
            Some(matrix) => matrix.nests(&self.draft, lengths, sizes)?,
            None => vec![listed()?],
        };
        Ok(nests
            .into_iter()
            .map(|nest| Tiling { tile, nest })
            .collect())
    }

    /// Plans one tile up to where its buffers lie. With `staging` no run
    /// writes the tile it reads.
    pub fn plan_tile(
        &self,
        tiling: &Tiling,
        hardware: &Hardware,
        staging: bool,
        bench: &mut Bench,
        plan: &mut Plan,
    ) -> Result<(), Refusal> {
        plan.clear();
        (plan.tile, plan.loops) = (tiling.tile, tiling.nest);
        let (lengths, mut held) = (&self.space.lengths, self.space.held.iter());
        let cut = |(axis, &held): (usize, &bool)| held && plan.tile[axis] < lengths[axis];
        if let Some(axis) = held.by_ref().enumerate().position(cut) {
            return Err(Refusal::limit(format!(
                "a tile of {} cuts axis {axis}, which the kernel holds whole: a view merges it into another dim, a scale holds one block along it, or a reduction no unit carries across tiles reduces it",
                plan.tile[axis]
            )));
        }
        plan.store_lag = i64::from(self.matrix.is_some());
        let program = &self.draft.program;
        let values = 0..program.values.len();
        let tiles = values.map(|value| self.space.tile(program, value, plan));
        bench.tiles.clear();
        bench.tiles.extend(tiles);
        if let Some(pool) = &self.pool {
            self.widen_pool_tile(pool, &mut bench.tiles);
        }
        let mut assembler = Assembler {
            way: self,
            links: &self.links,
            hardware,
            plan,
            tiles: &bench.tiles,
            refused: Cell::default(),
            at: &mut bench.runs,
        };
        assembler.assemble()?;
        let mut keeper = Keeper {
            way: self,
            links: &self.links,
            runs: &bench.runs,
            tiles: &bench.tiles,
            plan,
            at: &mut bench.storage,
            staging,
        };
        keeper.keep()?;
        keeper.write_passes(hardware)
    }

    /// The steps on which the tiles of a value lie in the slice it is lined up
    /// with. No run reads a slice from inside a tile.
    fn slice_steps(
        &self,
        value: ValueId,
        tiles: &[Result<Tile, Refusal>],
        plan: &Plan,
    ) -> Result<Steps, Refusal> {
        let program = &self.draft.program;
        let slice = self.space.moving_slice(value, plan).map(|(slice, _)| slice);
        let maker = slice.and_then(|slice| Some((slice, program.maker(slice)?)));
        let Some((slice, op)) = maker else {
            return Ok(Steps::default());
        };
        let (&OpKind::Slice { dim, start, .. }, Some(source)) =
            (&program[op].kind, program.source(op))
        else {
            return Ok(Steps::default());
        };
        let tile = tiles[source].as_ref().map_err(Clone::clone)?;
        let inside = Inside::new(&tile[dim], start, program.shape(slice)[dim], plan)?;
        let whole = inside
            .filter(|inside| inside.end.is_none())
            .and_then(|inside| inside.whole);
        let Some(whole) = whole else {
            return Err(self.cuts_slice(slice, source, plan));
        };
        if start != 0 {
            return Err(Refusal::unbuilt(format!(
                "{} starts {start} into {}; reading a window that moves with the grid from past its first tile is not built",
                program.values[slice].name, program.values[source].name
            )));
        }
        Ok(whole)
    }

    /// The refusal of a slice that does not start and end on tiles.
    fn cuts_slice(&self, slice: ValueId, source: ValueId, plan: &Plan) -> Refusal {
        let values = &self.draft.program.values;
        let tile = self.space.moving_slice(slice, plan);
        Refusal::unbuilt(format!(
            "a tile of {} cuts the dim {} is sliced along, and {} does not start and end on its tiles; reading a window that moves with the grid from a part of a tile is not built",
            tile.map_or(1, |(_, axis)| plan.tile[axis]),
            values[source].name,
            values[slice].name
        ))
    }

    /// Where a piece starts in its cat, and the steps on which it fills the
    /// cat's tile; None when the tile holds all pieces.
    fn piece_steps(
        &self,
        cat: OpId,
        dim: usize,
        piece: ValueId,
        tiles: &[Result<Tile, Refusal>],
        plan: &Plan,
    ) -> Result<Option<(i64, Steps)>, Refusal> {
        let program = &self.draft.program;
        let joined = program[cat].results[0];
        let own = |value: ValueId| {
            let tile = tiles[value].as_ref().map_err(Clone::clone)?;
            Ok::<Dim, Refusal>(tile[dim])
        };
        let (tile, length) = (own(joined)?, program.shape(joined)[dim]);
        if tile.size == length {
            return Ok(None);
        }
        // A value joined twice counts as its last piece.
        let places = program.pieces(cat, dim).filter(|p| p.0 == piece);
        let start = places.last().map_or(0, |(_, start)| start);
        let inside = Inside::new(&tile, start, program.shape(piece)[dim], plan)?;
        let alike = own(piece)?.loops == tile.loops;
        let steps = inside.filter(|inside| alike && inside.end.is_none());
        match steps.and_then(|inside| inside.whole) {
            Some(steps) => Ok(Some((start, steps))),
            None => Err(Refusal::unbuilt(format!(
                "a tile of {} cuts the {length} elements a cat joins inside its piece {}; a tile holding runs of two pieces is not built",
                tile.size,
                program.values[piece].name
            ))),
        }
    }

    /// The load that brings a value, if one does more than copy it.
    pub fn load(&self, value: ValueId) -> Option<&Load> {
        self.loads.iter().find(|load| load.value == value)
    }
    /// The name of an output tile: `out`, or `out0`, `out1` and so on.
    pub fn result_name(&self, place: usize) -> Name {
        let stem = match self.draft.results.len() {
            1 => Stem::Word("out"),
            _ => Stem::Numbered("out", place),
        };
        Name {
            stem,
            ..Name::default()
        }
    }
}

/// The ways one kernel is planned: a cat cut into its pieces, and the same cat
/// joined on chip; or heads that the output writer splits behind a product,
/// and the same left to a run of its own. Where a constant can spare a stage, or
/// a reduction hand its results on in the same pass, also the first way without
/// that.
pub fn ways(kernel: &Kernel, hardware: &Hardware) -> Result<Vec<Way>, Refusal> {
    let program = &kernel.program;
    let order = &program.main().order;
    let never = |op: &&OpId| {
        matches!(
            program[**op].kind,
            OpKind::GroupNorm | OpKind::BatchNorm | OpKind::OtherWindow
        )
    };
    if let Some(&op) = order.iter().find(never) {
        return Err(units::no_stage(&program[op]));
    }
    let has = |test: fn(&OpKind) -> bool| order.iter().any(|&op| test(&program[op].kind));
    if has(OpKind::packs_outliers) && has(|kind| matches!(kind, OpKind::Cat { .. })) {
        return Err(Refusal::unbuilt("a cat beside an outlier quantize"));
    }
    check_cat_dtypes(program)?;
    let (first, cut) = Way::new(kernel, hardware, true)?;
    let mut ways = vec![first];
    if cut && ways[0].matrix.is_none() {
        let joined = Way::new(kernel, hardware, false);
        ways.extend(joined.map(|(way, _)| way));
    }
    let splits = |matrix: &Matrix| matrix.splits_heads(&ways[0].draft, hardware);
    if ways[0].matrix.as_ref().is_some_and(splits) {
        ways.push(ways[0].clone());
        if let Some(matrix) = &mut ways[0].matrix {
            matrix.stores_split = true;
        }
    }
    // Each may take an op into a pass that then starts later or takes longer,
    // and save no other pass.
    if ways[0].draft.goes_on_behind_reduction() {
        ways.push(ways[0].clone());
        ways[0].goes_round = true;
    }
    if ways[0].draft.scales_by_constant() {
        let mut plain = ways[0].clone();
        plain.goes_round = false;
        ways.iter_mut().for_each(|way| way.spares_stages = true);
        ways.push(plain);
    }
    Ok(ways)
}

/// Refuses a cat of pieces that are stored in another dtype than the cat. The
/// copies that bring a piece or store it move bytes, and what reads the cat would
/// read the piece in the wrong one.
fn check_cat_dtypes(program: &Program) -> Result<(), Refusal> {
    for &op in &program.main().order {
        let cat = &program[op];
        if !matches!(cat.kind, OpKind::Cat { .. }) {
            continue;
        }
        let whole = &program.values[cat.results[0]].stored_as;
        for piece in cat.operands().map(|piece| &program.values[piece]) {
            if piece.elements() > 0 && piece.stored_as != *whole {
                return Err(Refusal::unbuilt(format!(
                    "{} joins {} in {}, which is stored in {}; a pass that casts a piece of a cat is not built",
                    cat.name,
                    piece.name,
                    whole.name(),
                    piece.stored_as.name()
                )));
            }
        }
    }
    Ok(())
}

/// Refuses a kernel with more copies than the sync pass has counters: one per
/// unit and per result, per input not read whole one for each reader that
/// slices or moves it and one for all others, and one per operand of a product
/// that is an input.
fn check_counters(
    draft: &rewrites::Draft,
    loads: &[Load],
    matrix: Option<&Matrix>,
) -> Result<(), Refusal> {
    // One counter of the build is kept by the compiler.
    const COUNTERS: usize = NUM_COUNTERS - 1;
    let units = 1 + usize::from(matrix.is_some());
    let program = &draft.program;
    let moved = |op: &OpId| {
        let sliced = matches!(program[*op].kind, OpKind::Slice { .. });
        sliced || loads.iter().any(|load| load.ops.first() == Some(op))
    };
    let by_product = |op: &OpId| {
        let product = matrix.filter(|matrix| !moved(op) && matrix.does(*op));
        product.is_some()
    };
    let copies = |input| {
        let readers = program.readers(input).filter(|op| !by_product(op));
        let (own, others): (Vec<OpId>, Vec<OpId>) = readers.partition(moved);
        own.len() + usize::from(!others.is_empty())
    };
    let operands = matrix.map_or(0, |matrix| matrix.loaded(draft).count());
    let inputs = program
        .main()
        .inputs
        .iter()
        .filter(|&&v| !draft.is_whole(v));
    let inputs = inputs.map(|&v| copies(v)).sum::<usize>();
    let needed = units + draft.results.len() + operands + inputs;
    if needed > COUNTERS {
        return Err(Refusal::limit(format!(
            "{needed} counters, more than the sync pass's {COUNTERS} (32 in the RTL, soc/src/main/scala/Voyager.scala numCounters; one kept by the compiler)"
        )));
    }
    Ok(())
}

/// A pool loops over the batch, rows, columns and channels of its result.
fn pool_loops(draft: &rewrites::Draft, pool: &Pool) -> Start {
    let program = &draft.program;
    let op = program.main().order[0];
    let axes = if pool.channels_last {
        [0, 1, 2, 3]
    } else {
        [0, 3, 1, 2]
    };
    let result = program[op].results[0];
    let source = program.source(op).unwrap_or(result);
    let mut lengths = vec![0; axes.len()];
    for (&axis, &length) in axes.iter().zip(program.shape(result)) {
        lengths[axis] = length;
    }
    let entries = axes.map(Entry::Loop).to_vec();
    Start {
        lengths,
        known: vec![(source, entries.clone()), (result, entries)],
        done: vec![op],
        product: None,
    }
}

/// Why two groups may not fuse, whatever a plan of them would cost.
///
/// `prologue` holds the ops ahead of a matrix op, `taps` the size of a conv's
/// window.
#[pyfunction]
pub fn fusion_refusal(
    outlier_matrix: bool,
    ends_group: bool,
    prologue: Vec<String>,
    taps: i64,
) -> Option<String> {
    const OUTLIER: &str = "(decided: fusion README, Special rules, quantize_mx_outlier)";
    const PROLOGUE: &str =
        "(decided: fusion README, Fusion Pattern, An anchor with a prologue and an epilogue)";
    if outlier_matrix {
        return Some(format!(
            "an outlier quantize never joins a matrix op, whose tiling it would restrict {OUTLIER}"
        ));
    }
    if ends_group {
        return Some(format!("an outlier quantize ends its group {OUTLIER}"));
    }
    let expanded = |op: &&String| EXPANDED_OPS.contains(&op.as_str()) || *op == "group_norm";
    if let Some(op) = prologue.iter().filter(expanded).min() {
        return Some(format!(
            "{op} is never the prologue of a matrix op {PROLOGUE}"
        ));
    }
    (taps > 1).then(|| format!("a conv wider than one tap takes no prologue {PROLOGUE}"))
}
