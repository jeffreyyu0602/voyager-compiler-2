//! The numbers of a run that instructions hold, and those the CPU computes from. One that lies in
//! DRAM is copied to the scratchpad, where the CPU reads it, once, ahead of the first step that
//! uses it.
use super::dispatch::dtype;
use super::function::Writer;
use crate::codegen::ir::module::{Arg, Operation, Result, Space, Type, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::layout_of;
use indexmap::IndexMap;

/// The most elements of a tensor that are copied at once for several numbers in it. To send one
/// more copy takes the CPU as long as DRAM takes for some thousands of them.
const MOST_ELEMENTS: i64 = 1024;

impl Writer<'_> {
    /// Whether the CPU computes a number that it keeps, from numbers alone.
    pub fn computes_number(&self, operation: &Operation) -> bool {
        let is_kept = |&result: &ValueId| self.stays_on_cpu(result);
        let reads = operation.target == ops::LOCAL_SCALAR_DENSE && self.lowering.keeps_numbers();
        reads || operation.results.first().is_some_and(is_kept)
    }

    /// An argument of an op that computes a number.
    pub fn number_arg(&mut self, arg: &Arg) -> Result<Arg> {
        match arg {
            Arg::Value(value) if self.is_number(*value) => Ok(Arg::Value(self.number(*value)?)),
            Arg::List(items) => {
                let items = items.iter().map(|item| self.number_arg(item));
                Ok(Arg::List(items.collect::<Result<_>>()?))
            }
            other => self.arg(other),
        }
    }

    /// Whether the CPU keeps a value for the instructions that hold it: a number.
    pub fn keeps(&self, value: ValueId) -> bool {
        self.lowering.keeps_numbers() && self.is_number(value)
    }

    /// What the CPU keeps of a value of one element.
    pub fn number(&mut self, value: ValueId) -> Result<ValueId> {
        let buffer = self.buffer(value)?;
        if self.to[buffer].typ.space() != Some(Space::Dram) {
            return Ok(buffer);
        }
        if !self.numbers.contains_key(&value) {
            self.read(value)?;
        }
        Ok(self.numbers[&value])
    }

    /// Whether a value is a tensor of one element.
    pub fn is_number(&self, value: ValueId) -> bool {
        let typ = &self.from[value].typ;
        matches!(typ, Type::Tensor { .. }) && typ.shape().iter().all(|&size| size == 1)
    }

    /// Reads a number from DRAM, with the others in a small tensor that it is an element of.
    fn read(&mut self, value: ValueId) -> Result<()> {
        let whole = self.seen_in(value);
        let mut wanted = vec![];
        self.find_numbers(whole, &mut wanted);
        let (mut tensor, mut size) = (self.buffer(whole)?, self.elements(whole));
        let is_shared = wanted.len() > 1 && wanted.contains(&value) && size <= MOST_ELEMENTS;
        if !is_shared || !is_dense(&self.to[tensor].typ) {
            (tensor, size, wanted) = (self.buffer(value)?, 1, vec![value]);
        }
        let start = layout_of(&self.to[tensor].typ).offset;
        let mut numbers: Vec<(i64, ValueId)> = vec![];
        for value in wanted {
            let buffer = self.buffer(value)?;
            let typ = self.to[buffer].typ.clone();
            let place = match (layout_of(&typ).offset, start) {
                (Some(own), Some(start)) => own - start,
                // The place in the tensor is known only to the run.
                _ => 0,
            };
            if let Some(&(_, kept)) = numbers.iter().find(|(own, _)| *own == place) {
                let kept = self.to.reshaped(kept, typ.shape())?;
                self.numbers.insert(value, kept);
                continue;
            }
            let name = format!("{}_number", self.from[value].name.replace('#', "_"));
            let (shape, dtype) = (typ.shape(), dtype(&typ));
            let kept = self.to.alloc(shape, &dtype, Space::Immediate, 1, &name)?;
            self.note_dtype(value, kept);
            self.numbers.insert(value, kept);
            numbers.push((place, kept));
        }
        let name = self.from[whole].name.replace('#', "_");
        let region = self.to.fill(vec![], |m, _| {
            let tensor = m.reshaped(tensor, &[size])?;
            let (dtype, cell) = (dtype(&m[tensor].typ), format!("{name}_cell"));
            let cell = m.alloc(&[size], &dtype, Space::Scratchpad, 1, &cell)?;
            m.load(tensor, cell, vec![Arg::Int(0)], vec![])?;
            for (place, kept) in numbers {
                let element = m.element_at(cell, vec![Arg::Int(place)])?;
                let shape = m[kept].typ.shape().to_vec();
                let args = vec![Arg::Value(m.reshaped(element, &shape)?)];
                m.compute_into(ops::CLONE, args, IndexMap::new(), &[kept], "number")?;
            }
            m.end(ops::YIELD, vec![])
        })?;
        let (name, none) = (format!("read_{name}"), IndexMap::new());
        self.to
            .create_node(ops::KERNEL, vec![], none, vec![region], vec![], &name)?;
        Ok(())
    }

    /// The tensor that a value is an element of, at a place that is known, or itself.
    fn seen_in(&self, value: ValueId) -> ValueId {
        let view = self
            .from
            .maker(value)
            .filter(|_| self.places.is_view(value));
        match view.map(|op| self.from[op].all_input_values()) {
            Some(read) if read.len() == 1 => self.seen_in(read[0]),
            _ => value,
        }
    }

    /// Finds the elements of a tensor that instructions hold or the CPU computes from.
    fn find_numbers(&self, tensor: ValueId, found: &mut Vec<ValueId>) {
        for &user in &self.from[tensor].users {
            let user = &self.from[user];
            let view = user.results.first().filter(|&&v| self.places.is_view(v));
            match view {
                Some(&view) if user.all_input_values().len() == 1 => self.find_numbers(view, found),
                None if self.takes_number(user, tensor) && !found.contains(&tensor) => {
                    found.push(tensor)
                }
                _ => {}
            }
        }
    }

    /// Whether an op is given a value as a number: in a kernel, or by the CPU.
    fn takes_number(&self, user: &Operation, value: ValueId) -> bool {
        let around = self.from[user.parent].parent;
        let in_kernel = around.is_some_and(|op| self.from[op].target == ops::KERNEL);
        self.is_number(value) && (in_kernel || self.computes_number(user))
    }

    fn elements(&self, value: ValueId) -> i64 {
        self.from[value].typ.shape().iter().product()
    }
}

/// Whether the elements of a buffer lie next to each other, in order.
fn is_dense(typ: &Type) -> bool {
    let strides = layout_of(typ).strides;
    let dims = typ
        .shape()
        .iter()
        .zip(&strides)
        .zip(layout_of(&typ.as_tensor()).strides);
    let mut dims = dims.filter(|((&size, _), _)| size != 1);
    dims.all(|((_, &own), dense)| own == dense)
}
