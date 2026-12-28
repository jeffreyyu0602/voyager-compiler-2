//! What a pass of the vector unit asks of the scratchpad's banks, launch by
//! launch.
use super::bandwidth::pool_switches;
use super::{is_block_quantize, reads_beside, record_writes, Layout, MatrixOpTile, Phase};
use crate::backend::voyager::hardware::{
    ceil, Hardware, ACCUMULATOR_ROUND_CYCLES, FOLD_PASS_CYCLES, REDUCER_ROUND_CYCLES,
    SECOND_TRIP_PASS_CYCLES, STAGES_PASS_CYCLES, VECTOR_DISPATCH_CYCLES,
};
use crate::codegen::ir::folds::Taps;
use crate::codegen::ir::module::Module;
use crate::codegen::ir::ops;
use crate::codegen::plan::*;

/// How a pass uses the pipeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Launch {
    /// Its ops take stages of one launch.
    Once,
    Softmax,
    LayerNorm,
    RmsNorm,
    /// A block quantize whose scales take a launch of their own.
    Scale,
    Pool {
        /// The tile it reads, as it names the dims.
        input: Dims,
        taps: Taps,
    },
}

impl Launch {
    pub fn of(module: &Module, plan: &Plan, pass: &Pass) -> Self {
        let launch = |op: &PassOp| {
            let (TileOp::Op(id) | TileOp::Pack(id) | TileOp::Unpadded(id)) = op.what else {
                return None;
            };
            Some(match module[id].target {
                ops::SOFTMAX | ops::SOFTMAX_ | ops::LOG_SOFTMAX_ => Self::Softmax,
                ops::LAYER_NORM => Self::LayerNorm,
                ops::RMS_NORM => Self::RmsNorm,
                // The last stage finds the scales of blocks along the lanes.
                _ if op.placed == Placed::Whole && is_block_quantize(module, id) => Self::Scale,
                _ => {
                    let taps = module.taps(id).ok()??;
                    let input = *op.operands.first()?;
                    Self::Pool {
                        input: sizes(plan, pass, input),
                        taps: match op.what {
                            TileOp::Unpadded(..) => Taps {
                                padding: Default::default(),
                                ..taps
                            },
                            _ => taps,
                        },
                    }
                }
            })
        };
        // The windows of a conv are the matrix unit's.
        let mut own = pass.ops.iter().filter(|op| op.placed == Placed::Whole);
        own.find_map(launch).unwrap_or(Self::Once)
    }
    pub fn count(self) -> usize {
        match self {
            Self::RmsNorm | Self::Scale => 2,
            Self::Softmax => 3,
            Self::LayerNorm => 4,
            Self::Once | Self::Pool { .. } => 1,
        }
    }
}

/// The sizes of an operand, as a view in front of its op names them.
fn sizes(plan: &Plan, pass: &Pass, operand: Operand) -> Dims {
    match operand {
        Operand::Made { op, .. } => {
            let op = &pass.ops[usize::from(op)];
            match op.what {
                TileOp::View(sizes) | TileOp::Resize(_, sizes) | TileOp::Dense(sizes) => sizes,
                _ => op
                    .operands
                    .first()
                    .map_or_else(Dims::default, |&first| sizes(plan, pass, first)),
            }
        }
        Operand::Read(read) => match &pass.reads[usize::from(read)].held {
            Held::Tile(_, Some(part)) => part.count,
            Held::Tile(buffer, None) => {
                let mut sizes = Dims::default();
                let tile = plan.buffers[*buffer].tile.iter();
                // As many as the tile has.
                tile.for_each(|dim| {
                    let _ = sizes.push(dim.size);
                });
                sizes
            }
            Held::Input(_) => Dims::default(),
        },
        _ => Dims::default(),
    }
}

/// What one pass reads or writes of a buffer, in rows of the last dimension.
struct Part {
    rows: i64,
    width: i64,
    /// From one row to the next in the buffer.
    pitch: i64,
}

impl Part {
    fn read(buffer: &Buffer, read: &Read) -> Self {
        let part = match &read.held {
            Held::Tile(_, part) => part.as_ref(),
            Held::Input(_) => None,
        };
        Self::of(buffer, part, read.padded.as_ref())
    }

    fn written(plan: &Plan, write: &Write) -> Self {
        let buffer = &plan.buffers[write.into];
        Self::of(buffer, write.part.as_ref(), write.padded.as_ref())
    }

    fn of(buffer: &Buffer, window: Option<&Window>, padded: Option<&Padded>) -> Self {
        if let Some((&width, rows)) = padded.and_then(|padded| padded.sizes.split_last()) {
            return Self {
                rows: rows.iter().product(),
                width,
                pitch: width,
            };
        }
        let pitch = buffer.tile.last().map_or(1, |dim| dim.size);
        let Some(window) = window else {
            return Self {
                rows: buffer.elements() / pitch,
                width: pitch,
                pitch,
            };
        };
        let (width, rows) = match window.count.split_last() {
            Some((&width, rows)) => (width, rows.iter().product()),
            None => (1, 1),
        };
        Self { rows, width, pitch }
    }

    fn elements(&self) -> i64 {
        self.rows * self.width
    }

    /// Rows cut off longer ones are walked as whole vectors.
    fn walked(&self, columns: i64) -> i64 {
        if self.width == self.pitch {
            self.elements()
        } else {
            self.rows * ceil(self.width, columns) * columns
        }
    }
}

/// The reduction a pass ends with, and whether the reducer folds rows into
/// single elements. Behind a view it is written like any other tile.
fn last_reduction(pass: &Pass) -> Option<Placed> {
    let last = pass.ops.last()?;
    if last.what == TileOp::Reciprocal {
        // The reciprocal a divisor is kept as leaves in whole vectors.
        return None;
    }
    let reduces = matches!(last.placed, Placed::Reducer | Placed::Accumulator);
    // A partial sum goes to its slot of a table in whole vectors.
    let mut parts = pass.writes.iter().filter_map(|write| write.part.as_ref());
    let to_slot = parts.any(|part| part.start.iter().any(|start| start.moves.is_some()));
    (reduces && !to_slot).then_some(last.placed)
}

/// How long the stages stall for a vector of results on its second trip.
fn round_cycles(fold: Placed) -> i64 {
    match fold {
        Placed::Reducer => REDUCER_ROUND_CYCLES,
        _ => ACCUMULATOR_ROUND_CYCLES,
    }
}

/// What a pass of the vector unit alone takes beside its vectors.
pub fn pass_cycles(pass: &Pass) -> i64 {
    match (fold_ahead(pass), last_reduction(pass)) {
        (Some(_), _) => SECOND_TRIP_PASS_CYCLES,
        (None, Some(_)) => FOLD_PASS_CYCLES,
        (None, None) => STAGES_PASS_CYCLES,
    }
}

/// Whether the ops behind a fold go on in its pass, on a second trip with so many vectors of
/// results; `folded`: the cycles in which the pass fetches what it folds. The CPU sends the
/// next pass while this one runs, so a pass of their own costs less unless this one is
/// shorter than the sending.
pub fn is_worth_a_second_trip(fold: Placed, folded: i64, results: i64) -> bool {
    let stalls = results * round_cycles(fold);
    folded + SECOND_TRIP_PASS_CYCLES + stalls < VECTOR_DISPATCH_CYCLES
}

/// The place of a fold whose results the stages compute on in the same pass.
fn fold_ahead(pass: &Pass) -> Option<usize> {
    let folds = |op: &PassOp| matches!(op.placed, Placed::Reducer | Placed::Accumulator);
    let fold = pass.ops.iter().rposition(folds)?;
    let mut behind = pass.ops[fold + 1..].iter();
    let computes = |op: &PassOp| matches!(op.placed, Placed::Stage { .. });
    behind.any(computes).then_some(fold)
}

/// The stream of the matrix-vector unit's results through the pipeline.
pub fn stream(
    plan: &Plan,
    layout: &Layout,
    pass: PassId,
    matrix_op: &MatrixOpTile,
    h: &Hardware,
) -> Phase {
    let run = &plan.passes[pass];
    let work = &layout.works[pass];
    let port = h.vector_port();
    let vector = |i: BufferId| h.lanes * i64::from(plan.buffers[i].stored_as.bits);
    // The unit hands over a vector of outputs per cycle.
    let groups = ceil(matrix_op.rows * matrix_op.columns, h.lanes);
    let mut words = vec![0.; plan.buffers.len()];
    for (i, _) in reads_beside(run, work) {
        words[i] += (groups * ceil(vector(i), port)) as f64;
    }
    for write in &run.writes {
        let i = write.into;
        words[i] += if i == work.output {
            groups as f64 * record_writes(vector(i), port / 8)
        } else {
            Part::written(plan, write).elements() as f64
        };
    }
    Phase::new(groups, plan.times(&run.on), words)
}

/// The launches of a pass stream the same tile, but differ in the scratch
/// tiles they read and write. Prices and placement use these same phases.
pub fn vector_phases(
    plan: &Plan,
    layout: &Layout,
    pass: PassId,
    h: &Hardware,
    phases: &mut Vec<Phase>,
) {
    let run = &plan.passes[pass];
    let work = &layout.works[pass];
    let dst = work.output;
    let port = h.vector_port();
    let bits = |i: BufferId| i64::from(plan.buffers[i].stored_as.bits);
    let record = |i: BufferId| record_writes(h.lanes * bits(i), port / 8);
    let beats = |i: BufferId| ceil(h.lanes * bits(i), port);
    let runs = plan.times(&run.on);
    let reads: Vec<_> = reads_beside(run, work)
        .map(|(i, read)| (i, Part::read(&plan.buffers[i], read)))
        .collect();
    let writes: Vec<_> = run
        .writes
        .iter()
        .map(|write| Part::written(plan, write))
        .collect();
    if let Launch::Pool { input: sizes, taps } = work.launch {
        let elements = writes.iter().map(|part| part.walked(h.array[1])).max();
        let elements = elements.unwrap_or(0);
        let input = reads.first().map_or(dst, |&(i, _)| i);
        let fetch = ceil(elements * taps.size.iter().product::<i64>(), h.lanes) * beats(input);
        let written = ceil(elements, h.lanes) as f64 * record(dst);
        let mut words = vec![0.; plan.buffers.len()];
        words[input] = fetch as f64;
        words[dst] += written;
        let own = fetch + pool_switches(&sizes, bits(input), &taps, h);
        // The fetch and the write have ports of their own, also on one buffer.
        phases.push(Phase {
            floor: written.max(own as f64),
            ..Phase::new(own, runs, words)
        });
        return;
    }
    let parts = || reads.iter().map(|(_, part)| part).chain(&writes);
    // An op whose operands are repeated along different dims makes more than any entry has.
    let made = run.ops.iter().map(|op| op.sizes.iter().product());
    let elements = parts()
        .map(|part| part.walked(h.array[1]))
        .chain(made)
        .max();
    let groups = ceil(elements.unwrap_or(0), h.lanes);
    // One element is fetched once and never sets the lane rate.
    let streams = reads.iter().filter(|(_, part)| part.elements() > 1);
    let input_rate = streams.map(|&(i, _)| beats(i)).max().unwrap_or(0) as f64;
    let transposed = run.ops.iter().any(|op| op.placed == Placed::Transpose);
    let input_rate = input_rate.max(if transposed {
        h.tiled_fetch_cycles()
    } else {
        0.
    });
    // A value broadcast along the rows is fetched once for each of them.
    // The widest entry says how many elements there are, and whether rows end in dims of
    // one element. Then no entry is broadcast along them.
    let widest = parts().max_by_key(|part| (part.elements(), part.width));
    let is_broadcast = |part: &Part| {
        let is_shorter = |widest: &Part| widest.width > 1 && part.elements() < widest.elements();
        part.width == 1 && widest.is_some_and(is_shorter)
    };
    let launches = work.launch.count();
    // Behind a fold each vector of results drains the pipeline once more.
    let fold = fold_ahead(run);
    let results = writes
        .first()
        .map_or(0, |part| ceil(part.elements(), h.lanes));
    let is_ahead = |buffer: BufferId| {
        let ops = run
            .ops
            .iter()
            .take(fold.map_or(run.ops.len(), |fold| fold + 1));
        let mut operands = ops.flat_map(|op| op.operands.iter());
        operands.any(|operand| match operand {
            Operand::Read(read) => {
                matches!(run.reads[usize::from(*read)].held, Held::Tile(id, _) if id == buffer)
            }
            _ => false,
        })
    };
    for step in 0..launches {
        let last = step + 1 == launches;
        let mut words = vec![0.; plan.buffers.len()];
        let mut floor = groups as f64 * input_rate;
        for (j, &(i, ref part)) in reads.iter().enumerate() {
            let skipped = match work.launch {
                // The scale and offset come in with the last launch, which
                // reads what the first ones kept of the input.
                Launch::LayerNorm => last == (j == 0),
                Launch::RmsNorm => j > 0 && !last,
                _ => false,
            };
            if skipped {
                continue;
            }
            words[i] += if is_broadcast(part) {
                part.elements()
            } else if fold.is_some() && !is_ahead(i) {
                results * beats(i)
            } else {
                groups * beats(i)
            } as f64;
        }
        for (j, &(table, i)) in run.scratch.iter().enumerate() {
            let normalized = table == Table::Normalized;
            let layer_norm = work.launch == Launch::LayerNorm;
            if j == step || j < step && (!layer_norm || !last || normalized) {
                words[i] += if normalized {
                    groups as f64 * record(i)
                } else {
                    (plan.buffers[i].elements() / h.lanes) as f64
                };
            }
        }
        if let Some(i) = work.scale.filter(|_| last || work.launch == Launch::Scale) {
            words[i] += if work.launch == Launch::Scale && last {
                groups * beats(i)
            } else {
                plan.buffers[i].elements()
            } as f64;
        }
        for &i in work.entries.iter() {
            words[i] += ceil(plan.buffers[i].elements() * bits(i), port) as f64;
        }
        if let Some(reduction) = last_reduction(run) {
            let size = writes.first().map_or(0, Part::elements);
            words[dst] += if reduction == Placed::Reducer {
                size as f64
            } else {
                ceil(size, h.lanes) as f64 * record(dst)
            };
        } else if fold.is_some() {
            words[dst] += results as f64 * record(dst);
            let round = fold.map_or(0, |fold| round_cycles(run.ops[fold].placed));
            floor += (results * round) as f64;
        } else if last {
            words[dst] += groups as f64 * record(dst);
        }
        // Every launch that writes a tile, also the one a layer norm keeps,
        // takes the cycles of the pass's own results.
        let kept = run.scratch.get(step).map(|&(table, _)| table);
        let writes_all = fold.is_none() && last_reduction(run).is_none();
        if kept == Some(Table::Normalized) || last && writes_all {
            let scales = f64::from(u8::from(work.scale.is_some()));
            floor = floor.max(groups as f64 * (record(dst) + scales));
        }
        let mut phase = Phase::new(0, runs, words);
        phase.floor = phase.floor.max(floor);
        phases.push(phase);
    }
}
