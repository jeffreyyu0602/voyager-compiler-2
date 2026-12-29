//! What a load or a store costs (`cost.md`, "One copy").
use crate::backend::trainium::hardware::{bits, Hardware};
use crate::backend::trainium::instructions::{row_elements, Instruction};
use crate::codegen::plan::{ceil, Buffer, BufferId, DmaCopy, Layout, Plan, Window};
use crate::codegen::planning::moves::strides;

/// The dims that an access of a DMA can have.
pub const DMA_DIMS: usize = 5;
/// A load of so many bytes, in whole blocks of rows, goes in pieces.
const STREAMED_BYTES: i64 = 1 << 20;
const PIECE_BYTES: i64 = 1 << 18;

/// One copy of a tile.
#[derive(Default)]
pub struct Copied {
    pub ns: f64,
    pub bytes: f64,
    /// Its DMA instructions; of a padded load on average over the blocks.
    pub instructions: f64,
}

/// Each copy that a buffer has.
pub fn of_buffer(plan: &Plan, buffer: BufferId) -> impl Iterator<Item = &DmaCopy> + '_ {
    let own = &plan.buffers[buffer];
    let whole = own.load.iter().chain(&own.store);
    let passes = plan.passes.iter();
    let parts = passes.flat_map(move |pass| {
        let parts = pass.loads.iter().chain(&pass.stores);
        let parts = parts.filter(move |part| part.buffer == buffer);
        parts.map(|part| &part.copy)
    });
    whole.chain(parts)
}

/// The dims of a tile in DRAM, each as size and stride; neighbours that go on in each other
/// are one.
fn joined(sizes: &[i64], strides: &[i64]) -> Vec<(i64, i64)> {
    let mut all: Vec<(i64, i64)> = vec![];
    for (&size, &stride) in sizes.iter().zip(strides).filter(|dim| *dim.0 > 1) {
        match all.last_mut() {
            Some(outer) if outer.1 == size * stride => *outer = (outer.0 * size, stride),
            _ => all.push((size, stride)),
        }
    }
    all
}

/// The dims of a tile in DRAM that lie along the partitions, if so many elements lie along
/// one: each as size and stride, the outermost first; neighbours that go on in each other
/// are one.
fn ahead_of(row: i64, dims: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let mut ahead: Vec<(i64, i64)> = vec![];
    let mut left = row;
    for &(size, stride) in dims.iter().rev() {
        // A dim can lie on both sides.
        let inner = size.min(left);
        left /= inner.max(1);
        let (size, stride) = (size / inner, stride * inner);
        match ahead.last_mut() {
            _ if size == 1 => {}
            Some((own, inside)) if stride == *own * *inside => *own *= size,
            _ => ahead.push((size, stride)),
        }
    }
    ahead.reverse();
    ahead
}

/// Of a tile that is swapped behind its load, the first of the dims whose runs lie along
/// the partitions as it lands; all others but the last one are ahead.
pub fn first_of_run(sizes: &[i64], strides: &[i64]) -> usize {
    let last = sizes.len() - 1;
    let mut run = 1;
    let mut first = last;
    while first > 0 && (strides[first - 1] == run || sizes[first - 1] == 1) {
        first -= 1;
        run *= sizes[first];
    }
    first
}

/// The sizes of a tile as a copy lands it, and its strides in DRAM. One that is swapped
/// behind the load lands with whole runs along the partitions.
pub fn landed(buffer: &Buffer, copy: &DmaCopy) -> (Vec<i64>, Vec<i64>) {
    landed_in(sizes_of(buffer, copy), buffer, copy)
}

fn sizes_of(buffer: &Buffer, copy: &DmaCopy) -> Vec<i64> {
    let tile = copy.landed(buffer).iter();
    tile.map(|dim| dim.size).collect()
}

/// The same for a copy of fewer elements of each dim.
fn landed_in(mut sizes: Vec<i64>, buffer: &Buffer, copy: &DmaCopy) -> (Vec<i64>, Vec<i64>) {
    let mut strides = copy.strides.to_vec();
    if copy.is_staged {
        let first = first_of_run(&sizes_of(buffer, copy), &strides);
        let last = sizes.len() - 1;
        let run = sizes[first..last].iter().product();
        let (rows, stride) = (sizes[last], strides[last]);
        sizes.truncate(first);
        strides.truncate(first);
        sizes.extend([rows, run]);
        strides.extend([stride, 1]);
    }
    (sizes, strides)
}

/// How many elements of a tile lie along a partition as a copy lands it.
pub fn row_landed(buffer: &Buffer, copy: &DmaCopy) -> i64 {
    let (sizes, _) = landed(buffer, copy);
    let elements: i64 = sizes.iter().product();
    match buffer.layout {
        Some(Layout::Cut { parts }) => elements / parts,
        Some(Layout::Rows { along, .. }) => row_of(buffer, copy, along, &sizes),
        _ => elements,
    }
}

/// How many elements of a tile in rows lie along a partition as a copy lands it. It can
/// have the dims in another order, those of one element last.
fn row_of(buffer: &Buffer, copy: &DmaCopy, along: usize, sizes: &[i64]) -> i64 {
    let is_long = |size: &&i64| **size > 1;
    if copy.is_staged {
        return sizes.last().copied().unwrap_or(1);
    }
    let own = &buffer.tile[buffer.tile.len() - along..];
    let row = own.iter().map(|dim| dim.size).product();
    let mut inside = 1;
    let mut ends = sizes.iter().rev().map(|&size| {
        inside *= size;
        inside
    });
    if ends.any(|inside| inside == row) {
        return row;
    }
    if copy.moves.order.is_none() && sizes.len() == buffer.tile.len() {
        // A result that is cropped.
        return sizes[sizes.len() - along..].iter().product();
    }
    // A piece has rows of its own.
    let along = own.iter().filter(|dim| dim.size > 1).count();
    sizes.iter().rev().filter(is_long).take(along).product()
}

/// The same if the tensor lies in other dims than the copy counts by, with these `steps`.
/// Each partition then has whole runs, or few rows are cut: 5 rows of 512 lie as 2 of 1,280
/// by a copy for each part of a row, 6 rows of 32 as 64 of 3 do not.
pub fn is_copied_as(buffer: &Buffer, copy: &DmaCopy, shape: &[i64], steps: &[i64]) -> bool {
    let sizes = sizes_of(buffer, copy);
    let elements: i64 = sizes.iter().product();
    let inside: i64 = shape[1..].iter().product();
    let own = strides(&sizes).zip(copy.strides.iter()).zip(&sizes);
    let is_one_run = own
        .into_iter()
        .all(|((own, step), &size)| size == 1 || own == *step);
    let moves = &copy.moves;
    let is_plain = moves.order.is_none() && moves.pad.is_none() && moves.window.is_none();
    let is_whole = is_plain && !copy.is_staged && elements == buffer.elements();
    if !is_whole || !is_one_run || elements % inside != 0 {
        return false;
    }
    let sizes = [&[elements / inside], &shape[1..]].concat();
    let dims = joined(&sizes, steps);
    match buffer.layout {
        Some(Layout::Rows { along, copies: 1 }) => {
            let own = &buffer.tile[buffer.tile.len() - along..];
            let row: i64 = own.iter().map(|dim| dim.size).product();
            let mut inside = 1;
            dims.iter().rev().all(|&(size, _)| {
                let step = inside;
                inside *= size;
                step >= row || inside <= row || row % step == 0
            })
        }
        Some(Layout::Cut { parts }) => {
            elements % parts == 0 && is_cut_evenly(elements / parts, &dims)
        }
        _ => false,
    }
}

/// Whether so many elements a partition take whole steps of each dim of a tile.
fn is_cut_evenly(row: i64, dims: &[(i64, i64)]) -> bool {
    let mut left = row;
    dims.iter().rev().all(|&(size, _)| {
        let inner = size.min(left);
        let is_even = size % inner == 0 && left % inner == 0;
        left /= inner;
        is_even
    })
}

/// Whether the rows of a tile can be copied. A row is no single elements that lie apart. If
/// the rows do not lie evenly, each step of their outermost dim takes a copy, whose rows
/// start on partition 0 or fill a part of all.
pub fn is_copied(buffer: &Buffer, layout: Option<Layout>, copy: &DmaCopy, partitions: i64) -> bool {
    let (sizes, strides) = landed(buffer, copy);
    let dims = joined(&sizes, &strides);
    let row = match layout {
        Some(Layout::Rows { along, .. }) => row_of(buffer, copy, along, &sizes),
        Some(Layout::Cut { parts }) => {
            let elements: i64 = sizes.iter().product();
            if elements % parts != 0 || !is_cut_evenly(elements / parts, &dims) {
                return false;
            }
            elements / parts
        }
        _ => return true,
    };
    if copy.is_staged && row == 1 {
        // Single elements: the swap is there to have whole runs.
        return false;
    }
    // Of a padded tile only what lies inside of the tensor.
    let mut inside = sizes_of(buffer, copy);
    if let Some(pad) = &copy.moves.pad {
        let bounds = inside.iter_mut().zip(pad.bounds.iter());
        bounds.for_each(|(size, &bound)| *size = (*size).min(bound));
    }
    let (inside, apart) = landed_in(inside, buffer, copy);
    if row > 1 && joined(&inside, &apart).last().is_some_and(|dim| dim.1 != 1) {
        return false;
    }
    let ahead = ahead_of(row, &dims);
    let rows: i64 = ahead.iter().map(|&(size, _)| size).product();
    if matches!(layout, Some(Layout::Rows { copies, .. }) if copies > 1) {
        // A DMA goes to partitions side by side, so it copies all rows that lie there by turns.
        if rows * row != buffer.elements() {
            return false;
        }
    }
    let even = ahead.last().map_or(1, |&(size, _)| size);
    // The partitions, the blocks of 128 rows, and what lies along one of them.
    let along = 1 + usize::from(even > partitions) + dims_along(row, &dims);
    along <= DMA_DIMS
        && (ahead.len() < 2
            || rows <= partitions
            || even % partitions == 0
            || partitions % even == 0)
}

/// Over how many of the dims in DRAM a row of so many elements goes.
fn dims_along(row: i64, dims: &[(i64, i64)]) -> usize {
    let mut inside = 1;
    let sizes = dims.iter().rev().map(|dim| dim.0);
    let own = sizes.take_while(|size| {
        let is_open = inside < row;
        inside *= size;
        is_open
    });
    own.count()
}

/// The ns of one DMA instruction that moves rows of so many bytes, each in so many `pieces`.
fn moved(rows: i64, bytes: f64, pieces: i64, hardware: &Hardware) -> f64 {
    let rate = match rows <= hardware.dma_half_rate_partitions {
        true => hardware.dram_bandwidth / 2.,
        false => hardware.dram_bandwidth,
    };
    let own = rows as f64 * (bytes + pieces as f64 * hardware.dma_row_overhead_bytes) / rate;
    let idle = hardware.dma_copy_idle_ns * (hardware.dma_issue_ns / own).min(1.);
    (own + hardware.dma_copy_ns + idle).max(hardware.dma_issue_ns)
}

/// The copy that brings the rows of a tile, up to one a partition, by their positions.
pub fn gathered(buffer: &Buffer, hardware: &Hardware) -> Copied {
    let row = row_elements(buffer) * bits(buffer.stored_as) / 8;
    let bytes = buffer.elements() * bits(buffer.stored_as) / 8;
    even(bytes / row, row, false, hardware)
}

/// The DMA instructions for so many rows, each of so many bytes, that lie evenly in DRAM,
/// as how often and how many rows: one, one more for those behind the last whole 128, or
/// pieces of a long load.
pub fn parts(rows: i64, row: i64, is_long: bool, hardware: &Hardware) -> [(i64, i64); 3] {
    let (whole, rest) = (rows / hardware.partitions, rows % hardware.partitions);
    let parts = match is_long && rest == 0 {
        true => {
            let blocks = ceil(PIECE_BYTES, hardware.partitions * row).min(whole);
            [(whole / blocks, blocks), (1, whole % blocks), (0, 0)]
        }
        false => [(1, whole), (0, 0), (0, 0)],
    };
    let [one, two, _] = parts.map(|(times, blocks)| (times, blocks * hardware.partitions));
    [one, two, (1, rest)]
}

/// What the copies of so many rows cost, each of so many bytes, that lie evenly in DRAM.
pub fn even(rows: i64, row: i64, is_long: bool, hardware: &Hardware) -> Copied {
    in_pieces(rows, row, 1, is_long, hardware)
}

/// The same of rows that lie in so many `pieces` each.
fn in_pieces(rows: i64, row: i64, pieces: i64, is_long: bool, hardware: &Hardware) -> Copied {
    let mut copied = Copied {
        bytes: (rows * row) as f64,
        ..Copied::default()
    };
    for (times, rows) in parts(rows, row, is_long, hardware) {
        if times * rows > 0 {
            copied.ns += times as f64 * moved(rows, row as f64, pieces, hardware);
            copied.instructions += times as f64;
        }
    }
    copied
}

/// Of a dim of a tile, the elements that lie ahead of the tensor, and how many inside of it.
pub type Inside = [i64; 2];

/// What blocks of a dim have inside of a tensor, as the share of the blocks that have it. So
/// many blocks of so many elements, one every `pitch`; `before`: the elements that are padded
/// ahead of the tensor's own.
pub fn inside(blocks: i64, pitch: i64, size: i64, [before, own]: [i64; 2]) -> Vec<(f64, Inside)> {
    let mut cases: Vec<(f64, Inside)> = vec![];
    for block in 0..blocks {
        let start = block * pitch - before;
        let ahead = (-start).clamp(0, size);
        let inside = [ahead, ((start + size).min(own) - start.max(0)).max(0)];
        let share = 1. / blocks as f64;
        match cases.iter_mut().find(|case| case.1 == inside) {
            Some(case) => case.0 += share,
            None => cases.push((share, inside)),
        }
    }
    cases
}

/// A tile of so many rows, each `copies` times, whose elements lie one behind the other along
/// a partition; `pitch`: from a row to the one 128 further on.
#[derive(Clone, Copy)]
pub struct Rows {
    pub rows: i64,
    pub row: i64,
    pub copies: i64,
    pub pitch: i64,
}

/// What a `memset` sets of a tile: by how far apart and how many, the partitions first.
pub struct Set {
    pub first: i64,
    pub dims: Vec<[i64; 2]>,
}

impl Set {
    /// The elements that each partition has of it.
    pub fn elements(&self) -> i64 {
        self.dims[1..].iter().map(|dim| dim[1]).product()
    }
}

/// What has to be set of a tile of these `sizes` whose load brings only what is `inside`: each
/// side that lies outside, or the whole tile if that is faster. The load comes behind and
/// writes over what is set of its own.
pub fn outside(tile: Rows, sizes: &[i64], inside: &[Inside], hardware: &Hardware) -> Vec<Set> {
    let is_whole = |(&size, own): (&i64, &Inside)| *own == [0, size];
    if sizes.iter().zip(inside).all(is_whole) {
        return vec![];
    }
    let blocks = ceil(tile.rows, hardware.partitions);
    let width = blocks * tile.pitch;
    let partitions = (tile.rows * tile.copies).min(hardware.partitions);
    let whole = Set {
        first: 0,
        dims: vec![[width, partitions], [1, width]],
    };
    let time = |own: &Set| {
        let elements = own.elements();
        super::ns(Instruction::Simd { elements }, hardware)
    };
    let sides = sides(tile, sizes, inside, hardware.partitions);
    match sides {
        Some(sides) if sides.iter().map(time).sum::<f64>() < time(&whole) => sides,
        _ => vec![whole],
    }
}

/// The sides of a tile that lie outside; None if one is no single access.
fn sides(tile: Rows, sizes: &[i64], inside: &[Inside], partitions: i64) -> Option<Vec<Set>> {
    let blocks = ceil(tile.rows, partitions);
    let width = blocks * tile.pitch;
    let mut sides = vec![];
    for (dim, (&size, &[ahead, count])) in sizes.iter().zip(inside).enumerate() {
        let step: i64 = sizes[dim + 1..].iter().product();
        for [from, to] in [[0, ahead], [ahead + count, size]] {
            if to <= from {
                continue;
            }
            if step >= tile.row {
                // Rows, one behind the other.
                if tile.copies > 1 || step % tile.row != 0 || sizes[..dim].iter().any(|&n| n > 1) {
                    return None;
                }
                let [from, to] = [from, to].map(|own| own * step / tile.row);
                let (block, last) = (from / partitions, (to - 1) / partitions);
                let (start, end) = (from - block * partitions, to - block * partitions);
                let (start, count) = match last == block {
                    true => aligned(start, end),
                    false => (0, partitions),
                };
                sides.push(Set {
                    first: start * width + block * tile.pitch,
                    dims: vec![[width, count], [1, (last - block + 1) * tile.pitch]],
                });
                continue;
            }
            if step * size > tile.row {
                return None;
            }
            // Columns, of all rows.
            let mut dims = vec![[width, (tile.rows * tile.copies).min(partitions)]];
            dims.extend((blocks > 1).then_some([tile.pitch, blocks]));
            for ahead in 0..dim {
                let step: i64 = sizes[ahead + 1..].iter().product();
                dims.extend((step < tile.row && sizes[ahead] > 1).then_some([step, sizes[ahead]]));
            }
            dims.push([1, (to - from) * step]);
            if dims.len() > MOST_DIMS {
                return None;
            }
            sides.push(Set {
                first: from * step,
                dims,
            });
        }
    }
    Some(sides)
}

/// The dims of an access: the partitions, and three along each.
const MOST_DIMS: usize = 4;

/// The partitions from `start` to `end`, with those ahead of them that an instruction has to
/// begin at (`planner/README.md`, section 1): the first one and how many.
fn aligned(start: i64, end: i64) -> (i64, i64) {
    let begins = [(96, 32), (64, 64), (32, 32)];
    let fits = |&&(first, most): &&(i64, i64)| first <= start && end - first <= most;
    let first = begins.iter().find(fits).map_or(0, |own| own.0);
    (first, end - first)
}

/// Whether a load of so many bytes goes in pieces.
pub fn is_long(bytes: i64) -> bool {
    bytes >= STREAMED_BYTES
}

/// How many rows of a part of a tile, with so many elements each, one copy takes on chip: those
/// that lie one behind the other, or whole blocks of them that lie evenly apart.
fn run_on_chip(buffer: &Buffer, part: &Window, row: i64, partitions: i64) -> i64 {
    let sizes: Vec<i64> = buffer.tile.iter().map(|dim| dim.size).collect();
    let steps = part.step.iter().zip(strides(&sizes));
    let apart: Vec<i64> = steps.map(|(step, stride)| step * stride).collect();
    let next = row_elements(buffer);
    match ahead_of(row, &joined(&part.count, &apart))[..] {
        [.., (blocks, apart), (rows, step)]
            if step == next && rows == partitions && apart % (partitions * next) == 0 =>
        {
            blocks * rows
        }
        [.., (rows, step)] if step == next => rows,
        _ => 1,
    }
}

/// One copy of a tile, or of a `part` of it. `inside`: of each dim the elements that lie inside
/// of the tensor, if it is a padded load: only these are copied.
pub fn price(
    buffer: &Buffer,
    copy: &DmaCopy,
    is_load: bool,
    part: Option<&Window>,
    inside: Option<&[i64]>,
    hardware: &Hardware,
) -> Copied {
    let (whole, _) = landed(buffer, copy);
    let row = row_landed(buffer, copy);
    let (sizes, strides) = match inside {
        Some(inside) => landed_in(inside.to_vec(), buffer, copy),
        None => landed(buffer, copy),
    };
    let elements: i64 = sizes.iter().product();
    if elements == 0 {
        return Copied::default();
    }
    let has_one_row = whole.iter().product::<i64>() == row;
    // The row has as many dims as that of the whole tile.
    let mut ends = (0..whole.len()).rev();
    let first = ends.find(|&dim| whole[dim..].iter().product::<i64>() >= row);
    let row = match inside {
        Some(_) => sizes[first.unwrap_or(0)..].iter().product(),
        None => row,
    };
    let element = bits(buffer.stored_as) / 8;
    let copies = match buffer.layout {
        Some(Layout::Rows { copies, .. }) if !copy.is_staged => copies,
        _ => 1,
    };
    let rows = elements / row;
    // Each run of rows with one stride is copied apart, and each repeat of a tile of several
    // rows.
    let dims = joined(&sizes, &strides);
    let piece = dims.last().filter(|dim| dim.1 == 1).map_or(1, |dim| dim.0);
    let mut run = ahead_of(row, &dims).last().map_or(1, |dim| dim.0);
    if let Some(part) = part.filter(|_| !copy.is_staged) {
        run = run.min(run_on_chip(buffer, part, row, hardware.partitions));
    }
    let (apart, run) = match has_one_row {
        true => (1, copies),
        false => (rows / run * copies, run),
    };
    let is_long = is_load && is_long(elements * copies * element);
    let one = in_pieces(run, row * element, ceil(row, piece), is_long, hardware);
    Copied {
        ns: apart as f64 * one.ns,
        bytes: apart as f64 * one.bytes,
        instructions: apart as f64 * one.instructions,
    }
}
