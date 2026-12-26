//! What the nest of a kernel with a sparse matrix has beside its dispatches.
//!
//! The matrix is packed in blocks: some rows of one slice of the reduction. A
//! quantize that sets outliers aside puts each block right behind the one
//! before and notes in a table where it starts. A product looks its blocks up
//! there and copies them on chip.
//!
//! The model's op has one array of pointers for the whole matrix, the packed
//! matrix has one a slice.
use super::create::ints;
use super::kernel::{At, Nest};
use super::{Metadata, Planned};
use crate::codegen::ir::module::{fail, Arg, Module, OpId, Result, Source, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::plan::{Loops, Plan, Sparse, Table, TileOp};
use indexmap::IndexMap;

/// The arguments of a product that name the arrays of its sparse operand.
const ARRAYS: [&str; 3] = ["A_data", "A_indices", "A_indptr"];

/// The matrix in DRAM.
pub struct Matrix {
    pub data: ValueId,
    pub indices: ValueId,
    pub pointers: ValueId,
    /// Where each block starts.
    pub table: ValueId,
}

/// The arrays of the sparse matrix a kernel packs or reads, as the function has
/// them: entries, columns and pointers.
pub fn arrays_of(from: &Module, kernel: OpId, planned: &Planned) -> Result<[ValueId; 3]> {
    let ops = planned.plan.passes.iter().flat_map(|pass| &pass.ops);
    if packs(&planned.plan) {
        let mut packers = ops.filter(|op| matches!(op.what, TileOp::Pack(_)));
        let packer = packers.next().and_then(|op| op.what.op());
        let Some(packer) = packer.map(|op| &from[planned.ops[&op]]) else {
            return fail("nothing packs the outliers");
        };
        let region = &from[from[kernel].regions[0]];
        let end = &from[region.operations[region.operations.len() - 1]];
        let given: Vec<&Arg> = end.arg("values")?;
        let mut arrays = vec![];
        for &made in &packer.results[..ARRAYS.len()] {
            match given.iter().position(|&arg| *arg == Arg::Value(made)) {
                Some(place) => arrays.push(from[kernel].results[place]),
                None => return fail("a sparse matrix that misses an array"),
            }
        }
        return Ok([arrays[0], arrays[1], arrays[2]]);
    }
    for op in ops.filter_map(|op| op.what.op()) {
        let op = &from[planned.ops[&op]];
        if op.target.schema().position(ARRAYS[0]).is_some() {
            let mut arrays = vec![];
            for name in ARRAYS {
                let Some(array) = op.arg::<Option<ValueId>>(name)? else {
                    return fail("a sparse matrix that misses an array");
                };
                arrays.push(outside(from, kernel, array));
            }
            return Ok([arrays[0], arrays[1], arrays[2]]);
        }
    }
    fail("nothing reads the sparse matrix")
}

/// What a value in a kernel's region is a view of, outside of the region.
fn outside(from: &Module, kernel: OpId, value: ValueId) -> ValueId {
    match from[value].source {
        Source::Result(op) if from[op].parent == from[kernel].regions[0] => {
            outside(from, kernel, from[op].all_input_values()[0])
        }
        _ => value,
    }
}

/// Whether the kernel makes the matrix, and does not read it.
pub fn packs(plan: &Plan) -> bool {
    plan.sparse.is_some_and(|sparse| sparse.counts.is_some())
}

/// The slices of the reduction a matrix is packed in, and the blocks of each.
pub fn slices_and_blocks(plan: &Plan) -> [i64; 2] {
    let last = plan.tile.len() - 1;
    [last, last - 1].map(|axis| plan.count(plan.loops_of(axis)))
}

impl Nest<'_> {
    fn matrix(&self) -> Option<(&Matrix, &Sparse)> {
        self.matrix.as_ref().zip(self.plan().sparse.as_ref())
    }

    /// The buffer of a table that the nest keeps itself.
    pub fn table(&self, wanted: Table) -> Option<usize> {
        let tables = self.plan().passes.iter().flat_map(|pass| &pass.scratch);
        let mut tables = tables.filter(|&&(table, _)| table == wanted);
        tables.next().map(|&(_, id)| id)
    }

    /// Before the loop: a product has the CPU know where the blocks start, a
    /// quantize starts to count.
    pub fn open_matrix(&self, m: &mut Module) -> Result<()> {
        let Some((matrix, sparse)) = self.matrix() else {
            return Ok(());
        };
        let table = self.tiles[sparse.table];
        let Some(counts) = sparse.counts else {
            let shape = m[table].typ.shape().to_vec();
            // A view between the kernels may have dropped dims of one element.
            let whole = m.reshaped(matrix.table, &shape)?;
            return m.load(whole, table, vec![Arg::Int(0); shape.len()], vec![]);
        };
        let position = self.table(Table::Position);
        for buffer in position.into_iter().chain([counts]) {
            m.fill_with(self.tiles[buffer], 0)?;
        }
        Ok(())
    }

    /// The slot of the blocks of a step's rows: a slot after the other on the
    /// steps that go to other rows.
    pub fn gathered_slot(&self, m: &mut Module, sparse: &Sparse, at: &At) -> Result<Arg> {
        let plan = self.plan();
        let stays = |place: &usize| sparse.on.iter().any(|on| on.loops.contains(*place));
        let moves = (0..plan.loops.len()).filter(|place| !stays(place));
        let moves = moves.fold(Loops::default(), |all, place| all.with(Loops::one(place)));
        let turn = self.index(m, moves, at)?;
        m.arith(
            ops::REMSI,
            &turn,
            &Arg::Int(plan.buffers[sparse.data].slots),
        )
    }

    /// Copies the blocks of a step's rows on chip, one behind the other.
    pub fn gather(&self, m: &mut Module, metadata: &mut Metadata, at: &At) -> Result<()> {
        let Some((matrix, sparse)) = self.matrix().filter(|(_, sparse)| sparse.counts.is_none())
        else {
            return Ok(());
        };
        let gathers = self.holds(m, &sparse.on, at)?;
        m.when(&gathers, |m| {
            let tile = &self.plan().buffers[sparse.pointers].tile;
            let mut place = vec![];
            for dim in tile.iter() {
                place.push(self.index(m, dim.loops, at)?);
            }
            let Some((rows, slice)) = place.split_last() else {
                return fail("pointers without a slice");
            };
            let batch = &slice[..slice.len() - 1];
            let pointers = self.tile(m, sparse.pointers, at)?;
            let length = m[pointers].typ.shape()[tile.len() - 1];
            let pointers = m.reshaped(pointers, &with_ones(batch.len(), length))?;
            let first = element(m, pointers, &Arg::Int(0))?;
            let count = sparse.blocks_per_tile;
            m.repeat((0, count), vec![], |m, block, _| {
                let before = m.arith(ops::MULI, rows, &Arg::Int(count))?;
                let row_block = m.arith(ops::ADDI, &before, block)?;
                let mut there = slice.to_vec();
                there.push(row_block);
                let table = self.tiles[sparse.table];
                let from = m.element_at(table, there)?;
                let from = m.read_number(from)?;
                let row = m.arith(ops::MULI, block, &Arg::Int(sparse.rows_per_block))?;
                let start = element(m, pointers, &row)?;
                let behind = m.arith(ops::SUBI, &start, &first)?;
                let row = m.arith(ops::ADDI, &row, &Arg::Int(sparse.rows_per_block))?;
                let end = element(m, pointers, &row)?;
                let entries = m.arith(ops::SUBI, &end, &start)?;
                let copies = [(matrix.data, sparse.data), (matrix.indices, sparse.indices)];
                for (array, tile) in copies {
                    let tile = self.tile(m, tile, at)?;
                    let last = batch.len();
                    let into = m.along(tile, last, &behind, sparse.entries_per_block)?;
                    let from = [batch, &[from.clone()]].concat();
                    let count = vec![("count", counted(last, &entries))];
                    let load = m.copy(ops::ASYNC_LOAD, array, into, from, count)?;
                    metadata.filled.insert(m[load].name.clone(), sparse.fill);
                }
                Ok(vec![])
            })?;
            Ok(())
        })
    }

    /// Stores the block a step has packed behind the one before, and notes
    /// where it starts and where the next one will.
    pub fn pack(&self, m: &mut Module, metadata: &mut Metadata, at: &At) -> Result<()> {
        let Some((matrix, sparse)) = self.matrix().filter(|(_, sparse)| sparse.counts.is_some())
        else {
            return Ok(());
        };
        let (plan, rows) = (self.plan(), sparse.rows_per_block);
        let mut axes = vec![];
        for axis in 0..plan.tile.len() {
            axes.push(self.index(m, plan.loops_of(axis), at)?);
        }
        let [batch @ .., row_block, slice] = &axes[..] else {
            return fail("an outlier quantize without rows");
        };
        let Some(position) = self.table(Table::Position) else {
            return fail("a sparse matrix without a position");
        };
        let position = m.element_at(self.tiles[position], [batch, &[Arg::Int(0)]].concat())?;

        // Neighbours write the pointer they share twice, with the same value.
        let pointers = self.tile(m, sparse.pointers, at)?;
        let shown = m.reshaped(pointers, &with_ones(batch.len() + 1, rows + 1))?;
        let row = m.arith(ops::MULI, row_block, &Arg::Int(rows))?;
        let into = [batch, &[slice.clone(), row]].concat();
        m.store(shown, matrix.pointers, into, vec![])?;

        let end = element(m, pointers, &Arg::Int(rows))?;
        let start = element(m, pointers, &Arg::Int(0))?;
        let entries = m.arith(ops::SUBI, &end, &start)?;
        let first = m.read_number(position)?;
        for (tile, array) in [(sparse.data, matrix.data), (sparse.indices, matrix.indices)] {
            let tile = self.tile(m, tile, at)?;
            let tile = m.along(tile, batch.len(), &Arg::Int(0), sparse.entries_per_block)?;
            let into = [batch, &[first.clone()]].concat();
            let count = vec![("count", counted(batch.len(), &entries))];
            let store = m.copy(ops::ASYNC_STORE, tile, array, into, count)?;
            metadata.filled.insert(m[store].name.clone(), sparse.fill);
        }

        let there = [batch, &[slice.clone(), row_block.clone()]].concat();
        let noted = m.element_at(self.tiles[sparse.table], there)?;
        let shown = m.reshaped(position, &with_ones(batch.len() + 1, 1))?;
        let none = IndexMap::new();
        m.compute_into(
            ops::CLONE,
            vec![Arg::Value(shown)],
            none.clone(),
            &[noted],
            "note",
        )?;
        let args = vec![Arg::Value(position), entries];
        m.compute_into(ops::ADD_SCALAR, args, none, &[position], "position")
    }

    /// Stores the table a quantize has filled, behind its loop.
    pub fn close_matrix(&self, m: &mut Module) -> Result<()> {
        let Some((matrix, sparse)) = self.matrix().filter(|(_, sparse)| sparse.counts.is_some())
        else {
            return Ok(());
        };
        let table = self.tiles[sparse.table];
        let start = vec![Arg::Int(0); m[table].typ.shape().len()];
        m.store(table, matrix.table, start, vec![])
    }
}

/// The number at a place of the last dim of a buffer whose others have one
/// element.
fn element(m: &mut Module, buffer: ValueId, at: &Arg) -> Result<Arg> {
    let mut place = vec![Arg::Int(0); m[buffer].typ.shape().len()];
    let last = place.len() - 1;
    place[last] = at.clone();
    let element = m.element_at(buffer, place)?;
    m.read_number(element)
}

/// So many dims of one element, and one of `length`.
fn with_ones(ones: usize, length: i64) -> Vec<i64> {
    [&vec![1; ones][..], &[length]].concat()
}

/// How many entries a copy moves.
fn counted(batch: usize, entries: &Arg) -> Arg {
    let Arg::List(mut count) = ints(&vec![1; batch]) else {
        return Arg::None;
    };
    count.push(entries.clone());
    Arg::List(count)
}
