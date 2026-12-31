//! The function around the nests: every op of the model on whole tensors, on
//! the buffers that `places` has decided on.
use super::kernel::{Blocks, Nest};
use super::parts::{buffer_type, given_by, place_of};
use super::places::Places;
use super::sparse::{arrays_of, packs, slices_and_blocks, Matrix};
use super::{Dtypes, Kernel, Kernels, Lowering, Metadata, Planned};
use crate::codegen::ir::module::{
    fail, Arg, Module, OpId, Operation, Parameter, RegionId, Result, Source, Space, Type, Value,
    ValueId,
};
use crate::codegen::ir::ops;
use crate::codegen::plan::Held;
use indexmap::IndexMap;
use std::collections::HashMap;

/// Writes the new module, from the first operation of the old one to the last.
pub struct Writer<'a> {
    pub from: &'a Module,
    pub held: &'a Dtypes,
    pub kernels: &'a Kernels,
    pub lowering: &'a dyn Lowering,
    pub places: Places<'a>,
    pub to: Module,
    pub metadata: Metadata,
    /// What stands for each value of the old module: a buffer or a number.
    pub stands: HashMap<ValueId, Arg>,
    /// By the pointers of each sparse matrix that is packed: how many slices it
    /// has.
    pub slices: HashMap<ValueId, i64>,
    /// By these pointers in the new module: the table of where its blocks
    /// start.
    pub tables: HashMap<ValueId, ValueId>,
    /// By value whose buffer has rows behind its own, all of that.
    pub wider: HashMap<ValueId, ValueId>,
    /// By value of one element that the CPU has read from DRAM, what it keeps.
    pub numbers: HashMap<ValueId, ValueId>,
}

impl Writer<'_> {
    pub fn write_function(&mut self) -> Result<()> {
        // The labels beside the module tell a kernel, and an op of the model, by
        // its name: nothing in a nest may take it.
        for op in self.from.walk(self.from.body) {
            let operation = &self.from[op];
            let around = self.from[operation.parent].parent;
            let in_kernel = around.is_some_and(|op| self.from[op].target == ops::KERNEL);
            if !in_kernel && operation.target != ops::GET_ATTR {
                self.to.reserve_name(&operation.name);
            }
        }
        let function = &self.from[self.from[self.from.body].operations[0]];
        let body = &self.from[function.regions[0]];
        let given = body.arguments.iter().map(|&v| &self.from[v]);
        let given: Vec<_> = given
            .map(|value| (&*value.name, buffer_type(&value.typ, Space::Dram)))
            .collect();
        let region = self.to.create_region(given);
        let outer = self.to.inserting_at_end(region);
        for (&old, new) in body.arguments.iter().zip(self.to[region].arguments.clone()) {
            self.stand(old, new);
        }
        for op in self.places.operations(function.regions[0]) {
            if self.from[op].target == ops::GET_ATTR {
                self.write_parameter(op)?;
            }
        }
        for &op in &body.operations {
            self.write(op)?;
        }
        self.to.inserting_at(outer);
        let none = IndexMap::new();
        let args = function.args.clone();
        self.to
            .create_node(ops::FUNC, args, none, vec![region], vec![], &function.name)?;
        Ok(())
    }

    fn write(&mut self, op: OpId) -> Result<()> {
        let from = self.from;
        let operation = &from[op];
        let result = operation.results.first().copied();
        if let Some(result) = result.filter(|&result| self.places.is_view(result)) {
            if self.places.is_read(result) {
                self.buffer(result)?;
            }
            return Ok(());
        }
        let is_written = |v: &ValueId| self.stands.contains_key(v);
        if self.gives_numbers(operation) && result.as_ref().is_some_and(is_written) {
            // A kernel before it needed the number.
            return Ok(());
        }
        match (operation.target, result) {
            (ops::GET_ATTR, _) => Ok(()),
            (ops::KERNEL, _) => self.write_kernel(op),
            (ops::IF, _) => self.write_branches(operation),
            (ops::COPY_, _) => self.write_copy(operation),
            (ops::CAT, Some(whole)) if self.places.is_joined_in_place(whole) => {
                self.write_joined(operation, whole)
            }
            (_, Some(result)) if self.places.is_in_place(operation) => {
                self.write_update(op, result)
            }
            // The kernel that makes the blocks has stored them there.
            (ops::SCATTER_BLOCKS, _)
                if self
                    .places
                    .blocks_of(operation.all_input_values()[0])
                    .is_some() =>
            {
                Ok(())
            }
            _ => self.write_op(operation),
        }
    }

    /// An op that makes tensors: PyTorch's overload that writes into buffers.
    /// One that gives numbers, or nothing, stays as it is.
    fn write_op(&mut self, operation: &Operation) -> Result<()> {
        let computes_number = self.computes_number(operation);
        let mut given = |arg: &Arg| match computes_number {
            true => self.number_arg(arg),
            false => self.arg(arg),
        };
        let args = operation.args.iter().map(&mut given);
        let args = args.collect::<Result<_>>()?;
        let kwargs = operation.kwargs.iter();
        let kwargs = kwargs.map(|(name, arg)| Ok((name.clone(), given(arg)?)));
        let kwargs = kwargs.collect::<Result<IndexMap<_, _>>>()?;
        let (name, target) = (&operation.name, operation.target);
        if self.gives_numbers(operation) {
            let types = match target.schema().rule {
                Some(_) => vec![],
                None => self.from.types_of(&args_of(&operation.results)),
            };
            self.to.claim_name(name);
            let made = self
                .to
                .create_node(target, args, kwargs, vec![], types, name)?;
            for (&old, new) in operation.results.iter().zip(self.to[made].results.clone()) {
                self.stand(old, new);
            }
            return Ok(());
        }
        let mut outs = vec![];
        for &result in &operation.results {
            outs.push(self.buffer(result)?);
        }
        if [ops::EMPTY, ops::EMPTY_LIKE].contains(&target) {
            return Ok(());
        }
        self.to.claim_name(name);
        self.to.compute_into(target, args, kwargs, &outs, name)
    }

    fn gives_numbers(&self, operation: &Operation) -> bool {
        let is_number = |v: &ValueId| matches!(self.from[*v].typ, Type::Index | Type::Bool);
        operation.results.iter().all(is_number)
    }

    fn write_kernel(&mut self, op: OpId) -> Result<()> {
        let name = &self.from[op].name;
        let planned = match self.kernels.get(&op) {
            Some(Kernel::Nest(planned)) => planned,
            Some(Kernel::Attention(plan)) => return self.write_scheduled(op, plan.op),
            Some(Kernel::Scheduled { op: own, .. }) => return self.write_scheduled(op, *own),
            None => return fail(format!("{name}: a kernel without a plan")),
        };
        let matrix = self
            .write_matrix(op, planned)
            .map_err(|why| why.of_kernel(name))?;
        // The buffer that a result shares with others comes ahead of the
        // kernel's own.
        let given = &self.from[op].results;
        for &result in given {
            if self.places.get(result).is_some() {
                self.buffer(result)?;
            }
        }
        let mut results = vec![];
        for &result in given {
            results.push(self.buffer(result)?);
        }
        let reads = planned.plan.passes.iter().flat_map(|pass| &pass.reads);
        let reads: Vec<_> = reads.map(|read| read.held).collect();
        let (mut inputs, mut numbers) = (vec![], HashMap::new());
        let mut blocks = Blocks::default();
        for (nth, &value) in planned.inputs.iter().enumerate() {
            inputs.push(self.buffer(value)?);
            if reads.contains(&Held::Input(nth)) && self.keeps(value) {
                numbers.insert(nth, self.number(value)?);
            }
            let first = self.table_of(value).map(|first| self.buffer(first));
            blocks.inputs.push(first.transpose()?);
        }
        for &value in given {
            let first = self.table_of(value);
            blocks
                .results
                .push(first.map(|first| self.buffer(first)).transpose()?);
        }
        let mut nest = Nest {
            from: self.from,
            held: self.held,
            kernel: op,
            planned,
            lowering: self.lowering,
            inputs,
            numbers,
            results,
            matrix,
            blocks,
            tiles: vec![],
            own: vec![],
            steps: Arg::Int(planned.plan.steps()),
        };
        self.write_region(name, |m, metadata| nest.write(m, metadata))
    }

    /// The kernel `op` that runs the op `own` in a schedule of the backend.
    fn write_scheduled(&mut self, op: OpId, own: OpId) -> Result<()> {
        let (from, lowering) = (self.from, self.lowering);
        let results = from[op].results.iter();
        let outputs = results.map(|&result| self.buffer(result));
        let outputs = outputs.collect::<Result<Vec<_>>>()?;
        let mut buffers = HashMap::new();
        let region = from[own].parent;
        for &inside in &from[region].operations {
            for value in from[inside].all_input_values() {
                let is_inside = from
                    .maker(value)
                    .is_some_and(|maker| from[maker].parent == region);
                if !is_inside {
                    let buffer = match self.keeps(value) {
                        true => self.number(value)?,
                        false => self.buffer(value)?,
                    };
                    buffers.insert(value, buffer);
                }
            }
        }
        self.write_region(&from[op].name, |m, metadata| {
            lowering.scheduled(op, m, metadata, &buffers, &outputs)
        })
    }

    /// Writes the kernel `name`, whose region `nest` fills.
    fn write_region(
        &mut self,
        name: &str,
        nest: impl FnOnce(&mut Module, &mut Metadata) -> Result<()>,
    ) -> Result<()> {
        let metadata = &mut self.metadata;
        let region = self.to.fill(vec![], |m, _| {
            nest(m, metadata)?;
            m.end(ops::YIELD, vec![])
        });
        let region = region.map_err(|why| why.of_kernel(name))?;
        let none = IndexMap::new();
        self.to.claim_name(name);
        let made = self
            .to
            .create_node(ops::KERNEL, vec![], none, vec![region], vec![], name)?;
        match self.to[made].name == name {
            true => Ok(()),
            false => fail(format!("{name}: another operation has the kernel's name")),
        }
    }

    /// The buffers of the sparse matrix that a kernel packs or reads.
    fn write_matrix(&mut self, op: OpId, planned: &Planned) -> Result<Option<Matrix>> {
        if planned.plan.sparse.is_none() {
            return Ok(None);
        }
        let arrays = arrays_of(self.from, op, planned)?;
        let packs = packs(&planned.plan);
        let [slices, blocks] = slices_and_blocks(&planned.plan);
        if packs {
            for array in arrays {
                self.check_readers(array)?;
            }
            self.slices.insert(arrays[2], slices);
        }
        let [data, indices, pointers] = arrays.map(|array| self.buffer(array));
        let (data, indices, pointers) = (data?, indices?, pointers?);
        let table = match packs {
            true => {
                let Type::Memref { shape, dtype, .. } = self.to[pointers].typ.clone() else {
                    return fail("pointers without a buffer");
                };
                let shape = [&shape[..shape.len() - 1], &[blocks]].concat();
                let name = format!("{}_table", self.to[pointers].name);
                let table = self.to.alloc(&shape, &dtype, Space::Dram, 1, &name)?;
                self.tables.insert(pointers, table);
                table
            }
            false => match self.tables.get(&self.to.viewed(pointers)) {
                Some(&table) => table,
                None => {
                    return fail(
                        "its sparse operand is not made by a quantize_mx_outlier of the \
                         program, which stores the blocks that the unit reads; a load of a \
                         CSR of the whole matrix is not built",
                    )
                }
            },
        };
        Ok(Some(Matrix {
            data,
            indices,
            pointers,
            table,
        }))
    }

    /// Refuses a sparse matrix that anything but a kernel reads: it is stored
    /// as the blocks of the sparse unit, not as the op's CSR of the whole
    /// matrix.
    fn check_readers(&self, array: ValueId) -> Result<()> {
        for &user in &self.from[array].users {
            let op = &self.from[user];
            match op.results.first() {
                Some(&seen) if self.places.is_view(seen) => self.check_readers(seen)?,
                _ if self.from[op.parent]
                    .parent
                    .is_some_and(|op| self.kernels.contains_key(&op)) => {}
                _ => {
                    let (name, reader) = (&self.from[array].name, &op.name);
                    return fail(format!("%{name}: {reader} reads a packed sparse matrix"));
                }
            }
        }
        Ok(())
    }

    /// The shape in which a value is kept: that of the module, but the pointers
    /// of a packed matrix have an array for each slice.
    fn kept_shape(&self, value: ValueId) -> Vec<i64> {
        let mut shape = self.from[value].typ.shape().to_vec();
        if let Some(&slices) = self.slices.get(&self.places.held_by(value)) {
            shape.insert(shape.len() - 1, slices);
        }
        shape
    }

    /// Both branches write what they give into the buffers of the results. Only
    /// numbers are given as they are.
    fn write_branches(&mut self, operation: &Operation) -> Result<()> {
        let condition = self.arg(&operation.args[0])?;
        let mut numbers = vec![];
        for (nth, &result) in operation.results.iter().enumerate() {
            match self.from[result].typ {
                Type::Index | Type::Bool => numbers.push(nth),
                _ if self.from[result].users.is_empty() => {}
                _ => drop(self.buffer(result)?),
            }
        }
        let mut regions = vec![];
        for &side in &operation.regions {
            let region = self.to.create_region(vec![]);
            let outer = self.to.inserting_at_end(region);
            self.write_branch(side, operation, &numbers)?;
            self.to.inserting_at(outer);
            regions.push(region);
        }
        let none = IndexMap::new();
        let name = &operation.name;
        self.to.claim_name(name);
        let made = self
            .to
            .create_node(ops::IF, vec![condition], none, regions, vec![], name)?;
        for (nth, new) in numbers.into_iter().zip(self.to[made].results.clone()) {
            self.stand(operation.results[nth], new);
        }
        Ok(())
    }

    fn write_branch(&mut self, side: RegionId, whole: &Operation, numbers: &[usize]) -> Result<()> {
        let (&end, ops) = match self.from[side].operations.split_last() {
            Some(split) => split,
            None => return fail("a branch without an end"),
        };
        // What the CPU reads in a branch it has only there.
        let before = self.numbers.clone();
        for &op in ops {
            self.write(op)?;
        }
        self.numbers = before;
        for (nth, &result) in whole.results.iter().enumerate() {
            let is_read = !self.from[result].users.is_empty() && !numbers.contains(&nth);
            let Some(given) = given_by(self.from, side, nth)?.filter(|_| is_read) else {
                continue;
            };
            if !self.places.lies_at(given, result) {
                let into = self.buffer(result)?;
                self.copy(given, into)?;
            }
        }
        let given: Vec<&Arg> = self.from[end].arg("values")?;
        let given = numbers.iter().map(|&nth| self.arg(given[nth]));
        let given = given.collect::<Result<_>>()?;
        self.to.end(ops::SCF_YIELD, given)
    }

    /// What `copy_` writes can lie where it goes already.
    fn write_copy(&mut self, operation: &Operation) -> Result<()> {
        let (into, value) = (operation.arg("self")?, operation.arg("src")?);
        if self.places.lies_at(value, into) {
            return Ok(());
        }
        let (into, value) = (self.buffer(into)?, self.buffer(value)?);
        let types = vec![self.to[into].typ.as_tensor()];
        let args = args_of(&[into, value]);
        let none = IndexMap::new();
        self.to.claim_name(&operation.name);
        self.to
            .create_node(ops::COPY_, args, none, vec![], types, &operation.name)?;
        Ok(())
    }

    /// The pieces that no kernel has written into the buffer of a cat.
    fn write_joined(&mut self, operation: &Operation, whole: ValueId) -> Result<()> {
        let into = self.buffer(whole)?;
        let rank = self.from[whole].typ.shape().len();
        let dim = place_of(operation.arg("dim")?, rank);
        let mut start = 0;
        for piece in operation.arg::<Vec<ValueId>>("tensors")? {
            let count = self.from[piece].typ.shape()[dim];
            if !self.places.is_piece(piece, whole, start) {
                let part = self.to.along(into, dim, &Arg::Int(start), count)?;
                self.copy(piece, part)?;
            }
            start += count;
        }
        Ok(())
    }

    /// Replaces a part of a tensor where it lies.
    fn write_update(&mut self, op: OpId, result: ValueId) -> Result<()> {
        let into = self.buffer(result)?;
        let operation = &self.from[op];
        if let Some(part) = self.places.replaced(op).cloned() {
            if self.places.lies_there(&part) {
                return Ok(());
            }
            let start = self.arg(&part.start)?;
            let count = part.shape[part.dim];
            let there = self.to.along(into, part.dim, &start, count)?;
            let there = self.to.reshaped(there, self.from[part.by].typ.shape())?;
            return self.copy(part.by, there);
        }
        if operation.target != ops::INDEX_PUT {
            return self.write_slice(operation, into);
        }
        self.write_op(operation)
    }

    /// `slice_scatter` or `select_scatter`: a copy into the part it names.
    fn write_slice(&mut self, operation: &Operation, into: ValueId) -> Result<()> {
        let source: ValueId = operation.arg("src")?;
        let target = match operation.target {
            ops::SLICE_SCATTER => ops::SLICE,
            _ => ops::SELECT_INT,
        };
        let behind = operation.args[2..].iter().map(|arg| self.arg(arg));
        let behind = behind.collect::<Result<Vec<_>>>()?;
        let args = [vec![Arg::Value(into)], behind].concat();
        let part = self.to.create_view(target, args, &operation.name)?;
        let source = self.buffer(source)?;
        let types = vec![self.to[part].typ.as_tensor()];
        let args = args_of(&[part, source]);
        let none = IndexMap::new();
        self.to.claim_name(&operation.name);
        self.to
            .create_node(ops::COPY_, args, none, vec![], types, &operation.name)?;
        Ok(())
    }

    /// Has the CPU copy a value into a buffer.
    fn copy(&mut self, value: ValueId, into: ValueId) -> Result<()> {
        let name = &self.from[value].name;
        let value = Arg::Value(self.buffer(value)?);
        self.to
            .compute_into(ops::CLONE, vec![value], IndexMap::new(), &[into], name)
    }

    fn write_parameter(&mut self, op: OpId) -> Result<()> {
        let operation = &self.from[op];
        let result = operation.results[0];
        let path: &str = operation.arg("target")?;
        let parameter = &self.from.parameters()[path];
        let space = match self.is_table(result, parameter.is_state) {
            true => Space::Immediate,
            false => Space::Dram,
        };
        let typ = buffer_type(&parameter.typ, space);
        let parameter = Parameter {
            typ,
            ..parameter.clone()
        };
        self.to.keep_parameter(path, parameter)?;
        let (args, none) = (operation.args.clone(), IndexMap::new());
        let name = &operation.name;
        let made = self
            .to
            .create_node(ops::GET_ATTR, args, none, vec![], vec![], name)?;
        self.stand(result, self.to[made].results[0]);
        Ok(())
    }

    /// Whether every reader takes a parameter whole: it configures a unit, and
    /// no copy moves it, nor does a program write it (`is_state`).
    fn is_table(&self, value: ValueId, is_state: bool) -> bool {
        let elements: i64 = self.from[value].typ.shape().iter().product();
        let named = |user: &OpId| {
            let user = &self.from[*user];
            // One of which rows are gathered stays in DRAM.
            !ops::GATHERS.contains(&user.target) && user.is_table(value)
        };
        let users = &self.from[value].users;
        let is_number = elements == 1 && !self.is_loaded(value);
        !is_state && (is_number || users.iter().any(named))
    }

    /// Whether a kernel has a tile of a parameter, as its plan says.
    fn is_loaded(&self, value: ValueId) -> bool {
        let mut plans = self.kernels.values().filter_map(|kernel| match kernel {
            Kernel::Nest(planned) => Some(planned),
            _ => None,
        });
        plans.any(|planned| {
            let mut loads = planned
                .plan
                .buffers
                .iter()
                .filter_map(|own| own.load.as_ref());
            loads.any(|load| planned.inputs[load.tensor] == value)
        })
    }

    /// The buffer in which a value of the old module lies, or will.
    pub fn buffer(&mut self, value: ValueId) -> Result<ValueId> {
        if let Some(Arg::Value(buffer)) = self.stands.get(&value) {
            return Ok(*buffer);
        }
        if let Some(rows) = self.places.blocks_of(value).map(|place| place.of) {
            // The load of a block fills the rows behind the last one; a store needs room there.
            let buffer = match self.places.is_view(value) {
                true => self.buffer(rows)?,
                false => self.with_spare(rows)?,
            };
            self.stand(value, buffer);
            return Ok(buffer);
        }
        let shape = self.kept_shape(value);
        let buffer = match self.places.get(value).cloned() {
            Some(place) => {
                let mut whole = self.buffer(place.of)?;
                if let Some((dim, start)) = &place.part {
                    let start = self.arg(start)?;
                    whole = self.to.along(whole, *dim, &start, place.shape[*dim])?;
                }
                match self.places.is_regrouped(value) {
                    true => whole,
                    false => self.to.reshaped(whole, &shape)?,
                }
            }
            None => {
                let Value { name, typ, .. } = &self.from[value];
                let Type::Tensor { dtype, .. } = typ else {
                    return fail(format!("%{name} is no tensor"));
                };
                let name = format!("{}_out", name.replace('#', "_"));
                let space = match self.stays_on_cpu(value) {
                    true => Space::Immediate,
                    false => Space::Dram,
                };
                match self.places.spare.get(&value) {
                    None => self.to.alloc(&shape, dtype, space, 1, &name)?,
                    Some(spare) => {
                        let rows = shape[0];
                        let more = [&[rows + spare], &shape[1..]].concat();
                        let whole = self.to.alloc(&more, dtype, space, 1, &name)?;
                        self.wider.insert(value, whole);
                        self.to.along(whole, 0, &Arg::Int(0), rows)?
                    }
                }
            }
        };
        self.stand(value, buffer);
        Ok(buffer)
    }

    /// The buffer of a value with the rows behind its own.
    fn with_spare(&mut self, value: ValueId) -> Result<ValueId> {
        self.buffer(value)?;
        Ok(self.wider[&value])
    }

    /// The table of where the blocks start that a value is, if it lies in rows.
    fn table_of(&self, value: ValueId) -> Option<ValueId> {
        self.places.blocks_of(value)?.blocks
    }

    /// Whether a value is one element that the CPU computes from others and
    /// keeps itself: no kernel loads it, also not to tell where blocks lie.
    pub fn stays_on_cpu(&self, value: ValueId) -> bool {
        let one = |v: &ValueId| self.from[*v].typ.shape().iter().product::<i64>() == 1;
        let Source::Result(op) = self.from[value].source else {
            return false;
        };
        let op = &self.from[op];
        self.lowering.keeps_numbers()
            && op.regions.is_empty()
            && op.results == [value]
            && one(&value)
            && op.all_input_values().iter().all(one)
            && !self.is_returned(value)
            && !self.places.is_copied(value)
            && !self.places.is_table_of_blocks(value)
    }
    /// Whether the function gives a value, or a view of it, back.
    fn is_returned(&self, value: ValueId) -> bool {
        self.from[value].users.iter().any(|&user| {
            let user = &self.from[user];
            let seen = user.results.first().filter(|&&v| self.places.is_view(v));
            user.target == ops::RETURN || seen.is_some_and(|&seen| self.is_returned(seen))
        })
    }

    /// An argument of the old module in the new one.
    pub fn arg(&mut self, arg: &Arg) -> Result<Arg> {
        Ok(match arg {
            Arg::Value(value) => {
                if let (None, Source::Result(op)) =
                    (self.stands.get(value), self.from[*value].source)
                {
                    // Arithmetic that stands behind the kernel that needs it.
                    self.write(op)?;
                }
                self.stands[value].clone()
            }
            Arg::List(items) => Arg::List(
                items
                    .iter()
                    .map(|item| self.arg(item))
                    .collect::<Result<_>>()?,
            ),
            other => other.clone(),
        })
    }

    /// Notes what stands for a value, and the dtype PyTorch holds it in.
    fn stand(&mut self, old: ValueId, new: ValueId) {
        if self.to.viewed(new) == new {
            self.note_dtype(old, new);
        }
        self.stands.insert(old, Arg::Value(new));
    }

    /// Notes the dtype PyTorch holds a value in for a buffer that has it.
    pub fn note_dtype(&mut self, old: ValueId, new: ValueId) {
        if let Some(held) = self.held.get(&self.from[old].name) {
            let name = self.to[new].name.clone();
            self.metadata.dtypes.insert(name, held.clone());
        }
    }
}

fn args_of(values: &[ValueId]) -> Vec<Arg> {
    values.iter().map(|&v| Arg::Value(v)).collect()
}
