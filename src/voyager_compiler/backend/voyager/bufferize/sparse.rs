//! What the nest of a kernel with a sparse matrix has beside its passes.
//!
//! The matrix is packed in blocks: some rows of one slice of the reduction. A
//! quantize that sets outliers aside puts each block right behind the one
//! before ([`Nest::pack`]) and notes in a table where it starts. A product
//! looks its blocks up there and copies them on chip ([`Nest::gather`]).
use super::index::{Index, Scalar, Types};
use super::kernel::{copied, Indices, Nest};
use crate::plan::{BufferId, Plan, Sparse, Table};
use crate::program::{Arg, Args, Arithmetic::*, Memory, OpKind, Program, Source, Value, ValueId};
use crate::refusal::Refusal;
use std::collections::HashMap;

/// By the pointers of each sparse matrix in DRAM, the table of where its
/// blocks start.
pub type Tables = HashMap<ValueId, ValueId>;

/// The sparse matrix a kernel packs or reads: its tensors in DRAM.
pub struct Matrix {
    data: ValueId,
    indices: ValueId,
    pointers: ValueId,
    table: ValueId,
    /// The buffers a nest has for it beside those of an ordinary kernel.
    pub tiles: Vec<BufferId>,
}

/// The first results of a quantize that packs its outliers.
const ARRAYS: usize = 3;

impl Nest<'_> {
    fn sparse(&self) -> Option<(&Matrix, &Sparse)> {
        self.matrix.as_ref().zip(self.plan().sparse.as_ref())
    }

    /// Writes the buffers a sparse matrix brings.
    pub fn allocate_sparse(
        &mut self,
        name: &str,
        results: &[ValueId],
        index: &mut Index,
        tables: &mut Tables,
    ) -> Result<(), Refusal> {
        let Some(sparse) = &self.plan().sparse else {
            return Ok(());
        };
        let packs = sparse.counts.is_some();
        let matrix = match packs {
            true => self.allocate_arrays(name, results, index, tables)?,
            false => self.find_arrays(name, sparse, index, tables)?,
        };
        for &id in &matrix.tiles {
            self.allocate_tile(id, index)?;
        }
        if !packs {
            // The CPU reads it to address the copies of the blocks.
            let start = index.program.shape(matrix.table).iter();
            let start = start.map(|_| Scalar::Int(0)).collect();
            let args = copied(index, matrix.table, self.buffers[sparse.table], start);
            index.write("voyager.async_load.default", Args::positional(args), vec![])?;
        }
        self.matrix = Some(matrix);
        Ok(())
    }

    /// The arrays a quantize packs, and the table for those who read them.
    fn allocate_arrays(
        &self,
        name: &str,
        results: &[ValueId],
        index: &mut Index,
        tables: &mut Tables,
    ) -> Result<Matrix, Refusal> {
        let (kernel, plan) = (&self.planned.program, self.plan());
        let mut ops = kernel.main().order.iter().map(|&op| &kernel[op]);
        let packer = ops.find(|op| {
            matches!(
                op.kind,
                OpKind::BlockQuantize {
                    outliers: Some(_),
                    ..
                }
            )
        });
        let made = packer.map_or(&[][..], |op| &op.results);
        let mut arrays = vec![];
        for (nth, &array) in made.iter().take(ARRAYS).enumerate() {
            let mut returned = kernel.main().results.iter();
            let place = returned.position(|result| result.id() == Some(array));
            let result = place.map(|place| results[place]);
            let result = result.ok_or_else(|| missing(name))?;
            if is_returned(index, result) {
                return Err(Refusal::unbuilt(format!(
                    "{name}: the program returns the outlier CSR's result {nth}, which is stored as the SpMM unit's blocks, not as the op's CSR of the whole matrix"
                )));
            }
            arrays.push((array, result));
        }
        let (&[data, indices, pointers], Some(packer)) = (&arrays[..], packer) else {
            return Err(missing(name));
        };
        let source = packer
            .operands()
            .next()
            .map_or(&[][..], |v| kernel.shape(v));
        let &[ref batch @ .., rows, _] = source else {
            return Err(missing(name));
        };
        let last = plan.tile.len() - 1;
        let [blocks, slices] = [last - 1, last].map(|axis| plan.count(plan.loops_of(axis)));
        let shaped = |sizes: &[i64]| [batch, sizes].concat();
        let types = |v: ValueId| Types {
            computed_as: kernel.values[v].computed_as,
            stored_as: kernel.values[v].stored_as,
        };
        for (array, result) in [data, indices] {
            index.allocate(result, kernel.shape(array).to_vec(), types(array));
        }
        index.allocate(pointers.1, shaped(&[slices, rows + 1]), types(pointers.0));
        let table = index.program.values.len();
        index.program.values.push(Value {
            name: "alloc".to_owned(),
            shape: vec![],
            source: Source::Input,
            memory: Memory::Dram,
            ..kernel.values[pointers.0].clone()
        });
        index.allocate(table, shaped(&[slices, blocks]), types(pointers.0));
        tables.insert(pointers.1, table);
        Ok(Matrix {
            data: data.1,
            indices: indices.1,
            pointers: pointers.1,
            table,
            tiles: tables_of(plan),
        })
    }

    /// The arrays a product reads, which a kernel before it has packed.
    fn find_arrays(
        &self,
        name: &str,
        sparse: &Sparse,
        index: &mut Index,
        tables: &Tables,
    ) -> Result<Matrix, Refusal> {
        let kernel = &self.planned.program;
        let array = |argument| {
            let mut ops = kernel.main().order.iter().map(|&op| &kernel[op]);
            let mut value = ops.find_map(|op| op.args.get(argument).id())?;
            while let Some(view) = kernel.maker(value) {
                value = kernel[view].operands().next()?;
            }
            let place = kernel.main().inputs.iter().position(|&v| v == value)?;
            self.given(place).ok()
        };
        let arrays = ["A_data", "A_indices", "A_indptr"].map(array);
        let [Some(data), Some(indices), Some(pointers)] = arrays else {
            return Err(missing(name));
        };
        let packed = index.viewed(pointers);
        let Some(&table) = tables.get(&packed) else {
            return Err(Refusal::unbuilt(format!(
                "{name}: its outlier CSR is no result of a quantize_mx_outlier of the program (a program input); the SpMM unit reads the CSR as the blocks that op stores, and a load of a CSR of the whole matrix into blocks is not built"
            )));
        };
        keep_slices(index.program, pointers, packed)?;
        let mut tiles = vec![sparse.data, sparse.indices];
        tiles.extend(tables_of(self.plan()));
        Ok(Matrix {
            data,
            indices,
            pointers,
            table,
            tiles,
        })
    }

    /// Copies the blocks of a step's row tile into the next slot, one behind
    /// the other, on the steps that go to other blocks. `tiles` has the slot
    /// from then on.
    pub fn gather(
        &self,
        index: &mut Index,
        tiles: &mut [ValueId],
        at: &Indices,
    ) -> Result<(), Refusal> {
        let gathered = self.sparse().filter(|(_, sparse)| sparse.counts.is_none());
        let Some((matrix, sparse)) = gathered else {
            return Ok(());
        };
        let plan = self.plan();
        let stays = |position| sparse.on.iter().any(|on| on.loops.contains(position));
        let (mut turn, mut gathers) = (Scalar::Int(0), Scalar::Bool(true));
        for (position, l) in plan.loops.iter().enumerate().filter(|&(at, _)| !stays(at)) {
            turn = index.number(Mul, turn, Scalar::Int(l.steps));
            turn = index.number(Add, turn, at[position]);
        }
        let slot = Scalar::Int(plan.buffers[sparse.data].slots);
        let slot = index.number(Mod, turn, slot);
        for position in (0..plan.loops.len()).filter(|&position| stays(position)) {
            let first = index.number(Equal, at[position], Scalar::Int(0));
            gathers = index.both(gathers, first);
        }
        for id in [sparse.data, sparse.indices] {
            tiles[id] = self.pick(index, id, slot)?;
        }
        let [into, columns, pointers] =
            [sparse.data, sparse.indices, sparse.pointers].map(|id| tiles[id]);
        let copies = [(matrix.data, into), (matrix.indices, columns)];
        index.when(gathers, |index| {
            self.gather_blocks(index, sparse, matrix.table, pointers, copies, at)
        })
    }

    fn gather_blocks(
        &self,
        index: &mut Index,
        sparse: &Sparse,
        whole_table: ValueId,
        pointers: ValueId,
        copies: [(ValueId, ValueId); 2],
        at: &Indices,
    ) -> Result<(), Refusal> {
        let table = self.buffers[sparse.table];
        // A view between the two kernels may have dropped dims of one element.
        let dropped = index.program.shape(whole_table).len() - index.program.shape(table).len();
        let tile = &self.plan().buffers[sparse.pointers].tile;
        let place: Vec<_> = tile
            .iter()
            .map(|dim| self.index_of(index, dim.loops, at))
            .collect();
        let &[ref batch @ .., slice, rows] = &place[..] else {
            return Err(Refusal::invalid("pointers without a slice"));
        };
        let sizes: Vec<_> = tile.iter().map(|dim| dim.size).collect();
        let none = vec![Scalar::Int(0); sizes.len()];
        let of_slice = Some(batch.len());
        let pointers = index.window(pointers, &none, &sizes, &ones(sizes.len()), of_slice)?;
        let first = element(index, pointers, Scalar::Int(0))?;
        let first = index.read(first)?;
        let count = Scalar::Int(sparse.blocks_per_tile);
        index.repeat(
            0..sparse.blocks_per_tile,
            vec![Scalar::Int(0)],
            |index, carried| {
                let block = carried[0];
                let before = index.number(Mul, rows, count);
                let row_block = index.number(Add, before, block);
                let mut starts = vec![Scalar::Int(0); dropped];
                starts.extend(batch);
                starts.extend([slice, row_block]);
                let from = index.window(
                    table,
                    &starts,
                    &ones(starts.len()),
                    &ones(starts.len()),
                    None,
                )?;
                let from = index.read(from)?;
                let row = index.number(Mul, block, Scalar::Int(sparse.rows_per_block));
                let start = element(index, pointers, row)?;
                let start = index.read(start)?;
                let behind = index.number(Sub, start, first);
                let next = index.number(Add, block, Scalar::Int(1));
                let row = index.number(Mul, next, Scalar::Int(sparse.rows_per_block));
                let end = element(index, pointers, row)?;
                let end = index.read(end)?;
                let entries = index.number(Sub, end, start);
                for (array, tile) in copies {
                    let into = [&vec![Scalar::Int(0); batch.len()][..], &[behind]].concat();
                    let room = [&ones(batch.len())[..], &[sparse.entries_per_block]].concat();
                    let into = index.window(tile, &into, &room, &ones(room.len()), None)?;
                    let mut args = copied(index, array, into, [batch, &[from]].concat());
                    args.extend(
                        ["counter", "permutation", "padding", "value"]
                            .map(|name| (name, Arg::None)),
                    );
                    args.push(("count", counted(batch.len(), entries)));
                    let load = index.write(
                        "voyager.async_load.default",
                        Args::positional(args),
                        vec![],
                    )?;
                    fill(&mut index.program[load].kind, sparse.fill);
                }
                Ok(vec![next])
            },
        )?;
        Ok(())
    }

    /// Stores the block a step has packed behind the one before, and notes
    /// where it starts and where the next one will.
    pub fn pack(&self, index: &mut Index, tiles: &[ValueId], at: &Indices) -> Result<(), Refusal> {
        let packed = self.sparse().filter(|(_, sparse)| sparse.counts.is_some());
        let Some((matrix, sparse)) = packed else {
            return Ok(());
        };
        let (plan, rows) = (self.plan(), sparse.rows_per_block);
        let axes = (0..plan.tile.len()).map(|axis| self.index_of(index, plan.loops_of(axis), at));
        let axes: Vec<_> = axes.collect();
        let &[ref batch @ .., row_block, slice] = &axes[..] else {
            return Err(Refusal::invalid("an outlier quantize without rows"));
        };
        let table = self.buffers[sparse.table];
        let position = table_of(plan, Table::Position).map(|id| self.buffers[id]);
        let position =
            position.ok_or_else(|| Refusal::invalid("a sparse matrix without a position"))?;
        let one = ones(batch.len() + 1);
        let position = index.window(
            position,
            &[batch, &[Scalar::Int(0)]].concat(),
            &one,
            &one,
            None,
        )?;

        // Neighbours write the pointer they share twice, with the same value.
        let pointers = tiles[sparse.pointers];
        let of_slice = [&one[..], &[rows + 1]].concat();
        let shown = index.view(pointers, &of_slice)?;
        let row = index.number(Mul, row_block, Scalar::Int(rows));
        let args = copied(
            index,
            shown,
            matrix.pointers,
            [batch, &[slice, row]].concat(),
        );
        index.write(
            "voyager.async_store.default",
            Args::positional(args),
            vec![],
        )?;

        let end = element(index, pointers, Scalar::Int(rows))?;
        let end = index.read(end)?;
        let start = element(index, pointers, Scalar::Int(0))?;
        let start = index.read(start)?;
        let entries = index.number(Sub, end, start);
        let into = index.read(position)?;
        for (id, array) in [(sparse.data, matrix.data), (sparse.indices, matrix.indices)] {
            let mut args = copied(index, tiles[id], array, [batch, &[into]].concat());
            args.push(("counter", Arg::None));
            args.push(("count", counted(batch.len(), entries)));
            let store = index.write(
                "voyager.async_store.default",
                Args::positional(args),
                vec![],
            )?;
            fill(&mut index.program[store].kind, sparse.fill);
        }

        let one = ones(batch.len() + 2);
        let shown = index.view(position, &one)?;
        let args = Args::positional([("self", Arg::Value(shown))]);
        let start = index.compute_whole("aten.clone.default", args, shown)?;
        let place = [batch, &[slice, row_block]].concat();
        let noted = index.window(table, &place, &one, &one, None)?;
        index.insert(start, noted)?;
        let args = [("self", Arg::Value(position)), ("other", entries.into())];
        let args = Args::positional(args).or_default("alpha", Arg::Int(1));
        let next = index.compute_whole("aten.add.Tensor", args, position)?;
        index.insert(next, position)
    }

    /// Stores the table a quantize has filled, behind its loop.
    pub fn store_table(&self, index: &mut Index) -> Result<(), Refusal> {
        let packed = self.sparse().filter(|(_, sparse)| sparse.counts.is_some());
        let Some((matrix, sparse)) = packed else {
            return Ok(());
        };
        let start = index.program.shape(matrix.table).iter();
        let start = start.map(|_| Scalar::Int(0)).collect();
        let args = copied(index, self.buffers[sparse.table], matrix.table, start);
        index.write(
            "voyager.async_store.default",
            Args::positional(args),
            vec![],
        )?;
        Ok(())
    }
}

fn missing(name: &str) -> Refusal {
    Refusal::invalid(format!("{name}: a sparse matrix that misses an array"))
}

/// The buffer of a table that the nest keeps for its sparse matrix.
fn table_of(plan: &Plan, wanted: Table) -> Option<BufferId> {
    let tables = plan.passes.iter().flat_map(|pass| &pass.scratch);
    let mut tables = tables.filter(|&&(table, _)| table == wanted);
    tables.next().map(|&(_, id)| id)
}

fn tables_of(plan: &Plan) -> Vec<BufferId> {
    let tables = [Table::Position, Table::Blocks];
    tables
        .into_iter()
        .filter_map(|table| table_of(plan, table))
        .collect()
}

/// Whether the program returns a value or a view of it.
fn is_returned(index: &Index, value: ValueId) -> bool {
    let bodies = index.program.bodies.iter();
    let mut results = bodies.flat_map(|body| &body.results).filter_map(Arg::id);
    results.any(|result| index.viewed(result) == value)
}

/// Lets a view between the two kernels keep the slices of the pointers: the
/// model's op has one array of them, the packed matrix has one a slice.
fn keep_slices(program: &mut Program, pointers: ValueId, packed: ValueId) -> Result<(), Refusal> {
    let shape = program.shape(pointers).to_vec();
    let whole = program.shape(packed);
    let (Some(view), Some((&length, batch))) = (program.maker(pointers), shape.split_last()) else {
        return Ok(());
    };
    if pointers == packed || shape.len() >= whole.len() {
        return Ok(());
    }
    let shape = [batch, &[whole[whole.len() - 2], length]].concat();
    let source = program[view].operands().next();
    let source = source.ok_or_else(|| Refusal::invalid("a view of nothing"))?;
    let args = [("self", Arg::Value(source)), ("shape", Arg::ints(&shape))];
    program[view].args = Args::positional(args);
    program.values[pointers].shape = shape;
    Ok(())
}

fn ones(count: usize) -> Vec<i64> {
    vec![1; count]
}

/// One element of the last dim of a tensor whose other dims have one.
fn element(index: &mut Index, tensor: ValueId, at: Scalar) -> Result<ValueId, Refusal> {
    let one = ones(index.program.shape(tensor).len());
    let mut starts = vec![Scalar::Int(0); one.len()];
    starts[one.len() - 1] = at;
    index.window(tensor, &starts, &one, &one, None)
}

/// How many entries a copy moves.
fn counted(batch: usize, entries: Scalar) -> Arg {
    let mut count = vec![Arg::Int(1); batch];
    count.push(entries.into());
    Arg::List(count)
}

/// Tells what share of its room a counted copy is expected to move.
fn fill(copy: &mut OpKind, share: f64) {
    if let OpKind::Load(copy) | OpKind::Store(copy) = copy {
        copy.filled = Some(share);
    }
}
