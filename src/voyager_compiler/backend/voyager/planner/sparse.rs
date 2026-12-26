//! Sparse matrices, packed in blocks of rows and slices of the reduction: a
//! quantize packs its outliers so, a product gathers the blocks of its tile
//! and the sparse unit adds them.
use super::loops::{Limits, Space};
use super::passes::{sizes_of, Assembler, Item, Kept, Takes};
use super::rewrites::Draft;
use crate::backend::voyager::program::{
    Arg, Kernel, OpId, OpKind, SparseReader, SparseSource, ValueId,
};
use crate::backend::voyager::refusal::Refusal;
use crate::codegen::plan::*;

/// The sparse matrix a product adds to its input.
#[derive(Clone, Copy, Debug)]
pub struct SparseInput {
    /// The kernel that packs it, once that is planned.
    source: Option<SparseSource>,
    /// Another product that reads it, once that is planned.
    sibling: Option<SparseReader>,
    /// The entries it has room for.
    entries: i64,
    /// The share of its elements that are entries.
    rate: f64,
}

/// The blocks one tile gathers.
#[derive(Clone, Copy, Debug)]
pub struct Blocks {
    pub rows: i64,
    /// The entries a block has room for.
    pub entries: i64,
    pub count: i64,
}

impl SparseInput {
    pub fn new(draft: &Draft, op: OpId, kernel: &Kernel) -> Option<Self> {
        let op = &draft.program[op];
        let Arg::Value(data) = *op.args.get("A_data") else {
            return None;
        };
        Some(Self {
            source: kernel.sparse_source,
            sibling: kernel.sparse_reader,
            entries: *draft.program.shape(data).last()?,
            rate: op.outlier_rate,
        })
    }

    /// The tile of the rows and of the reduction that another kernel's cut of
    /// the matrix leaves, and what the rows are a multiple of.
    pub fn cut(&self, [rows, reduction]: [i64; 2]) -> ([Option<i64>; 2], i64) {
        match (self.sibling, self.source) {
            (Some(other), _) => (
                [
                    Some(rows / other.row_blocks),
                    Some(reduction / other.slices),
                ],
                1,
            ),
            (None, Some(source)) => ([None, Some(source.reduction)], source.rows),
            (None, None) => ([None; 2], 1),
        }
    }

    /// The blocks a tile of the rows and the reduction gathers. A matrix that
    /// no kernel has packed yet comes in one block a tile.
    pub fn blocks(&self, tile: [i64; 2], whole: [i64; 2]) -> Result<Blocks, Refusal> {
        let [rows, reduction] = tile;
        let share = self.entries as f64 / (whole[0] * whole[1]) as f64;
        let (block, entries) = match self.source {
            Some(source) => (source.rows, source.entries),
            None => (rows, ((rows * reduction) as f64 * share) as i64),
        };
        if rows % block != 0 {
            return Err(Refusal::limit(format!(
                "a row tile of {rows} is not a whole number of the CSR's {block}-row blocks (decided: Voyager README, Outlier GEMMs)"
            )));
        }
        if entries == 0 {
            return Err(Refusal::unbuilt(format!(
                "a {block}-row CSR block of a {reduction}-wide K tile has room for no outlier entry; the sparse gather sizes its copies by the block's entries"
            )));
        }
        Ok(Blocks {
            rows: block,
            entries,
            count: rows / block,
        })
    }

    /// The share of a block's room its entries are expected to fill.
    pub fn fill(&self, blocks: &Blocks, reduction: i64) -> f64 {
        self.rate * blocks.rows as f64 * reduction as f64 / blocks.entries as f64
    }
}

/// A quantize that moves its outliers to a sparse matrix: the last op of its
/// kernel.
#[derive(Clone, Copy, Debug)]
pub struct Packer {
    op: OpId,
    /// What it quantizes.
    pub source: ValueId,
    /// The elements of a row that one tile holds: a slice of the reduction as
    /// the product that reads the matrix cuts it.
    slice: i64,
    /// The rows of a tile of that product, once it is planned.
    read_rows: Option<i64>,
    /// The largest share of the elements that may go, and the expected one.
    share: f64,
    rate: f64,
}

/// The tiles of the sparse matrix that the runs of a kernel read or make.
#[derive(Clone, Copy, Debug)]
pub struct SparseTiles {
    pub blocks: Blocks,
    /// The share of a block's room its entries are expected to fill.
    pub fill: f64,
    /// The steps that move blocks.
    pub on: Steps,
    pub data: Kept,
    pub indices: Kept,
    pub pointers: Kept,
    pub table: Kept,
    pub counts: Option<Kept>,
}

/// The first results of a quantize that packs its outliers: the entries, their
/// columns and where each row of them starts.
const ARRAYS: usize = 3;

impl Packer {
    pub fn new(draft: &Draft, kernel: &Kernel) -> Result<Option<Self>, Refusal> {
        let program = &draft.program;
        let packs = |op: &OpId| {
            let OpKind::BlockQuantize {
                outliers: Some(share),
                blocks,
                ..
            } = &program[*op].kind
            else {
                return None;
            };
            Some((*op, program.source(*op)?, *share, blocks.size))
        };
        let Some((op, source, share, block)) = program.main().order.iter().find_map(packs) else {
            return Ok(None);
        };
        let &[.., rows, reduction] = program.shape(source) else {
            return Err(Refusal::invalid(format!(
                "{}: a {}-D activation has no rows to sweep",
                draft.name,
                program.shape(source).len()
            )));
        };
        for &op in &program.main().order {
            let OpKind::Softmax { dim, .. } = program[op].kind else {
                continue;
            };
            let rank = program.source(op).map_or(0, |v| program.shape(v).len());
            if dim + 1 != rank {
                return Err(Refusal::unbuilt(format!("a softmax along dim {dim} ahead of an outlier quantize, whose sweep keeps only the last dim whole")));
            }
        }
        let reader = kernel.sparse_reader;
        let slice = reader.map_or(reduction, |reader| reduction / reader.slices);
        let block = block.unwrap_or(1);
        if slice == 0 || reduction % slice != 0 || slice % block != 0 {
            return Err(Refusal::invalid(format!(
                "{}: K slice {slice} must divide K={reduction} and hold whole microscaling blocks of {block}",
                program[op].name
            )));
        }
        Ok(Some(Self {
            op,
            source,
            slice,
            read_rows: reader.map(|reader| rows / reader.row_blocks),
            share,
            rate: program[op].outlier_rate,
        }))
    }

    /// One slice of any number of rows of one matrix.
    pub fn limits(&self, space: &Space) -> Limits {
        let count = space.lengths.len();
        let mut largest = space.lengths.clone();
        largest[..count - 2].fill(1);
        largest[count - 1] = self.slice;
        let mut multiples = vec![1; count];
        multiples[count - 1] = self.slice;
        Limits {
            axes: (0..count).collect(),
            multiples,
            largest,
            whole_from: vec![None],
        }
    }

    /// The block that a tile of so many rows packs.
    fn blocks(&self, rows: i64) -> Result<Blocks, Refusal> {
        if let Some(tile) = self.read_rows.filter(|tile| tile % rows != 0) {
            return Err(Refusal::limit(format!(
                "a row block of {rows} does not divide the consumer's row tile of {tile}, which gathers whole blocks of the CSR (decided: Voyager README, Outlier GEMMs)"
            )));
        }
        let entries = ((rows * self.slice) as f64 * self.share) as i64;
        if entries == 0 {
            return Err(Refusal::unbuilt(format!(
                "a {rows}-row CSR block of a {}-wide K slice has room for no outlier entry at max_pct={}; the CSR store stages and stores a block's entries in tiles of that size",
                self.slice, self.share
            )));
        }
        Ok(Blocks {
            rows,
            entries,
            count: 1,
        })
    }

    /// Whether a value is an array of the sparse matrix, which the pass that
    /// packs it stores itself.
    pub fn packs(&self, draft: &Draft, value: ValueId) -> bool {
        draft.program[self.op].results[..ARRAYS].contains(&value)
    }
}

impl Assembler<'_> {
    /// The runs of a kernel that packs outliers. Those ahead of the quantize
    /// compute whole rows on the first slice; the quantize takes slice after
    /// slice, and the host keeps the count of the entries each has so far.
    pub fn pack(&mut self, packer: &Packer) -> Result<(), Refusal> {
        let (draft, plan) = (self.draft(), self.plan);
        let &[data, indices, pointers, scale, codes] = self.results(packer.op) else {
            return Err(Refusal::invalid("an outlier quantize of other results"));
        };
        let last = plan.tile.len() - 1;
        let rows = plan.tile[last - 1];
        let blocks = packer.blocks(rows)?;
        let slices = plan.count(plan.loops_of(last));
        if slices > 1 {
            self.at.on.push(Condition {
                loops: plan.loops_of(last),
                test: Test::Is(0),
            })?;
        }
        let ahead = self.links.computed.iter().copied();
        let ahead: Vec<OpId> = ahead.filter(|&op| op != packer.op).collect();
        self.take(&ahead)?;
        self.at.on = Steps::default();

        let batch = &draft.program.shape(packer.source)[..last - 1];
        let all = |behind: &[i64]| {
            let sizes = batch.iter().chain(behind);
            Few::collect(sizes.copied().map(Dim::whole))
        };
        let one = |size: i64| {
            let sizes = batch.iter().map(|_| 1).chain([size]);
            Few::collect(sizes.map(Dim::whole))
        };
        // The outlier filter ends with a vector of its own, also behind whole
        // ones that hold all entries (OutlierFilter.h).
        let lanes = self.hardware.lanes;
        let room = one((blocks.entries / lanes + 1) * lanes)?;
        let entries = Window::along(0, 0, &sizes_of(&one(blocks.entries)?));
        let tiles = SparseTiles {
            blocks,
            fill: packer.rate * (rows * packer.slice) as f64 / blocks.entries as f64,
            on: Steps::default(),
            data: self.part(Stem::Word("data"), room, data),
            indices: self.part(Stem::Word("indices"), room, indices),
            pointers: self.part(Stem::Word("indptr"), one(rows + 1)?, pointers),
            table: {
                let sizes = all(&[slices, plan.count(plan.loops_of(last - 1))])?;
                self.part(Stem::Word("table"), sizes, pointers)
            },
            counts: Some(self.part(Stem::Word("nnz"), all(&[slices])?, pointers)),
        };
        let counts = tiles.counts.unwrap_or_default();
        let position = self.part(Stem::Word("pos"), all(&[1])?, pointers);
        self.at.sparse = Some(tiles);

        // The dims of a tile that step with a loop.
        let moved = |axis: usize, by: i64| {
            let position = plan.loops_of(axis).iter().next();
            position.map(|position| (position, by))
        };
        let element = sizes_of(&one(1)?);
        let mut count = Window::along(0, 0, &element);
        for (dim, start) in count.start.iter_mut().enumerate() {
            let axis = if dim < last - 1 { dim } else { last };
            start.moves = moved(axis, 1);
        }
        let slice = self.slice_of_rows(packer, moved(last, packer.slice))?;
        let item = |what, takes, placed| Item {
            what,
            takes,
            gives: None,
            placed,
            streams: 0,
            groups: None,
            named: false,
        };
        let (id, run) = self.at.runs.add();
        run.reads.push((packer.source, slice));
        run.reads.push((counts, Some(count)));
        let asks = item(TileOp::Scalar, Takes::Kept(counts), Placed::None);
        let quantizes = item(TileOp::Pack(packer.op), Takes::Op(packer.op), Placed::Whole);
        run.items.extend([asks, quantizes]);
        run.writes.extend([
            (data, tiles.data, Some(entries)),
            (indices, tiles.indices, Some(entries)),
            (pointers, tiles.pointers, None),
            (scale, scale, None),
            (codes, codes, None),
        ]);
        run.tables
            .extend([(Table::Position, position), (Table::Blocks, tiles.table)]);
        self.at.done.push(id);

        // The pointer behind the last row is the count of the next block.
        let end = Window::along(last - 1, rows, &element);
        let (id, run) = self.at.runs.add();
        run.reads.push((tiles.pointers, Some(end)));
        let copies = item(TileOp::Clone, Takes::Kept(tiles.pointers), Placed::None);
        run.items.push(Item {
            gives: Some(counts),
            ..copies
        });
        run.writes.push((counts, counts, Some(count)));
        self.at.done.push(id);
        Ok(())
    }

    /// The part of the rows the kernel computes that one step quantizes, None
    /// when their tile holds no more.
    fn slice_of_rows(
        &self,
        packer: &Packer,
        moves: Option<(usize, i64)>,
    ) -> Result<Option<Window>, Refusal> {
        let (draft, source) = (self.draft(), packer.source);
        let mut sizes = self.sizes(source);
        let last = sizes.len() - 1;
        if sizes[last] == packer.slice {
            return Ok(None);
        }
        if self.at.renames[source].is_some() || self.links.cuts[source].is_some() {
            return Err(Refusal::unbuilt(format!(
                "{} quantizes slices of {}, a view of another tile; reading a slice of a view is not built",
                draft.program[packer.op].name, draft.program.values[source].name
            )));
        }
        sizes[last] = packer.slice;
        let mut window = Window::along(0, 0, &sizes);
        window.start[last].moves = moves;
        Ok(Some(window))
    }
}

/// The steps that gather the blocks of a product's tile: with the reduction
/// whole, those that go to other rows, else every one.
pub fn gathers(plan: &Plan, rows: usize, reduction: usize) -> Result<Steps, Refusal> {
    let place = plan.loops.iter().position(|l| l.axis == rows);
    let inside = plan.loops.iter().enumerate();
    let inside = inside.skip(place.map_or(0, |at| at + 1));
    let still = inside.filter(|(_, l)| l.steps > 1);
    let still = still.map(|(at, _)| Loops::one(at));
    let still = still.fold(Loops::default(), Loops::with);
    let once = !still.is_empty() && plan.count(plan.loops_of(reduction)) == 1;
    Few::collect(once.then_some(Condition {
        loops: still,
        test: Test::Is(0),
    }))
}
