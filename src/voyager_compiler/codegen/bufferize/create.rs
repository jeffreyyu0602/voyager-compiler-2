//! Short functions that each make one operation of a loop nest, at the insert
//! point. Arithmetic on numbers that are known is done here and makes none.
use crate::codegen::ir::module::{
    fail, Arg, Dtype, Module, OpId, RegionId, Result, Space, Type, ValueId,
};
use crate::codegen::ir::ops::{self, is_written, Target};
use indexmap::IndexMap;

/// Arithmetic.
impl Module {
    /// `lhs` and `rhs` taken together by an op of `arith`.
    pub fn arith(&mut self, op: Target, lhs: &Arg, rhs: &Arg) -> Result<Arg> {
        use Arg::{Bool, Int};
        match (op, lhs, rhs) {
            (ops::ADDI, Int(a), Int(b)) => return Ok(Int(a + b)),
            (ops::SUBI, Int(a), Int(b)) => return Ok(Int(a - b)),
            (ops::MULI, Int(a), Int(b)) => return Ok(Int(a * b)),
            (ops::DIVSI, Int(a), Int(b)) if *a >= 0 && *b > 0 => return Ok(Int(a / b)),
            (ops::REMSI, Int(a), Int(b)) if *a >= 0 && *b > 0 => return Ok(Int(a % b)),
            (ops::ADDI | ops::SUBI, x, Int(0)) | (ops::ADDI, Int(0), x) => return Ok(x.clone()),
            (ops::MULI | ops::DIVSI, x, Int(1)) | (ops::MULI, Int(1), x) => return Ok(x.clone()),
            (ops::MULI, _, Int(0)) | (ops::MULI, Int(0), _) | (ops::REMSI, _, Int(1)) => {
                return Ok(Int(0))
            }
            (ops::ANDI, x, Bool(true)) | (ops::ANDI, Bool(true), x) => return Ok(x.clone()),
            (ops::ANDI, _, Bool(false)) | (ops::ANDI, Bool(false), _) => return Ok(Bool(false)),
            (ops::ORI, x, Bool(false)) | (ops::ORI, Bool(false), x) => return Ok(x.clone()),
            (ops::ORI, _, Bool(true)) | (ops::ORI, Bool(true), _) => return Ok(Bool(true)),
            _ => {}
        }
        self.create_one(op, vec![lhs.clone(), rhs.clone()], &named(op))
    }

    /// Whether `predicate`, one of `arith.cmpi`, holds of two numbers.
    pub fn compare(&mut self, predicate: &str, lhs: &Arg, rhs: &Arg) -> Result<Arg> {
        if let (Arg::Int(a), Arg::Int(b)) = (lhs, rhs) {
            return Ok(Arg::Bool(match predicate {
                "eq" => a == b,
                "ne" => a != b,
                "slt" => a < b,
                "sle" => a <= b,
                "sgt" => a > b,
                "sge" => a >= b,
                _ => return fail(format!("no comparison is called {predicate}")),
            }));
        }
        let args = vec![Arg::Str(predicate.into()), lhs.clone(), rhs.clone()];
        self.create_one(ops::CMPI, args, predicate)
    }

    /// The index of each loop on step `step` of loops of these lengths, the
    /// last one the fastest. A loop of one step has index 0.
    pub fn delinearize(&mut self, step: &Arg, lengths: &[i64]) -> Result<Vec<Arg>> {
        let mut indices = vec![Arg::Int(0); lengths.len()];
        let long: Vec<_> = (0..lengths.len()).filter(|&at| lengths[at] > 1).collect();
        if let Arg::Int(mut left) = *step {
            for (index, length) in indices.iter_mut().zip(lengths).rev() {
                *index = Arg::Int(left % length);
                left /= length;
            }
        } else if let [one] = long[..] {
            indices[one] = step.clone();
        } else if !long.is_empty() {
            let basis = long.iter().map(|&at| lengths[at]).collect::<Vec<_>>();
            let args = vec![step.clone(), ints(&basis)];
            let made = self.create_ours(ops::DELINEARIZE_INDEX, args, "at")?;
            for (at, &index) in long.into_iter().zip(&self[made].results) {
                indices[at] = Arg::Value(index);
            }
        }
        Ok(indices)
    }
}

/// Loops and conditions.
impl Module {
    /// Does `then` where `condition` holds.
    pub fn when(
        &mut self,
        condition: &Arg,
        then: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        match condition {
            Arg::Bool(true) => then(self),
            Arg::Bool(false) => Ok(()),
            condition => {
                let region = self.fill(vec![], |module, _| {
                    then(module)?;
                    module.end(ops::SCF_YIELD, vec![])
                })?;
                let args = vec![condition.clone()];
                self.create_node(ops::IF, args, none(), vec![region], vec![], "cond")?;
                Ok(())
            }
        }
    }

    /// Does `then` with whether `condition` holds, in a branch for each.
    pub fn either(
        &mut self,
        condition: &Arg,
        mut then: impl FnMut(&mut Self, bool) -> Result<()>,
    ) -> Result<()> {
        if let Arg::Bool(holds) = condition {
            return then(self, *holds);
        }
        let mut regions = vec![];
        for holds in [true, false] {
            regions.push(self.fill(vec![], |module, _| {
                then(module, holds)?;
                module.end(ops::SCF_YIELD, vec![])
            })?);
        }
        let args = vec![condition.clone()];
        self.create_node(ops::IF, args, none(), regions, vec![], "cond")?;
        Ok(())
    }

    /// `yes` where `condition` holds, else `no`.
    pub fn select(&mut self, condition: &Arg, yes: &Arg, no: &Arg) -> Result<Arg> {
        match condition {
            Arg::Bool(true) => Ok(yes.clone()),
            Arg::Bool(false) => Ok(no.clone()),
            _ if yes == no => Ok(yes.clone()),
            condition => {
                let args = vec![condition.clone(), yes.clone(), no.clone()];
                self.create_one(ops::SELECT, args, "select")
            }
        }
    }

    /// Does `body` on each step from `lower` to `upper`. It is given the step
    /// and what the loop carries, and gives what it carries on. Returns what
    /// the loop ends with. One step needs no loop.
    pub fn repeat(
        &mut self,
        (lower, upper): (i64, i64),
        carried: Vec<Arg>,
        body: impl FnOnce(&mut Self, &Arg, &[Arg]) -> Result<Vec<Arg>>,
    ) -> Result<Vec<Arg>> {
        self.repeat_until((lower, &Arg::Int(upper), upper), carried, body)
    }

    /// The same up to a step that can be known in a run only, and is at most `most`.
    pub fn repeat_until(
        &mut self,
        (lower, upper, most): (i64, &Arg, i64),
        carried: Vec<Arg>,
        body: impl FnOnce(&mut Self, &Arg, &[Arg]) -> Result<Vec<Arg>>,
    ) -> Result<Vec<Arg>> {
        match most - lower {
            0 => return Ok(carried),
            1 => return body(self, &Arg::Int(lower), &carried),
            _ => {}
        }
        let mut given = vec![("i", Type::Index)];
        given.extend(carried.iter().map(|_| ("carried", Type::Index)));
        let region = self.fill(given, |module, given| {
            let given: Vec<_> = given.iter().map(|&v| Arg::Value(v)).collect();
            let next = body(module, &given[0], &given[1..])?;
            module.end(ops::SCF_YIELD, next)
        })?;
        let mut args = vec![Arg::Int(lower), upper.clone(), Arg::Int(1)];
        let mut kwargs = none();
        if !matches!(upper, Arg::Int(_)) {
            kwargs.insert("most".into(), Arg::Int(most));
        }
        if !carried.is_empty() {
            args.push(Arg::List(carried));
        }
        let made = self.create_node(ops::FOR, args, kwargs, vec![region], vec![], "loop")?;
        let results = self[made].results.iter();
        Ok(results.map(|&v| Arg::Value(v)).collect())
    }

    /// Makes a region that `body` fills, up to the op that ends it.
    pub fn fill(
        &mut self,
        given: Vec<(&str, Type)>,
        body: impl FnOnce(&mut Self, &[ValueId]) -> Result<()>,
    ) -> Result<RegionId> {
        let region = self.create_region(given);
        let outer = self.inserting_at_end(region);
        let arguments = self[region].arguments.clone();
        body(self, &arguments)?;
        self.inserting_at(outer);
        Ok(region)
    }

    /// Ends a region with `end`, a `yield` or `return` of these values.
    pub fn end(&mut self, end: Target, values: Vec<Arg>) -> Result<()> {
        self.create_ours(end, vec![Arg::List(values)], "end")?;
        Ok(())
    }
}

/// Buffers and copies.
impl Module {
    /// A buffer in which `slots` tiles take turns.
    pub fn alloc(
        &mut self,
        shape: &[i64],
        dtype: &Dtype,
        space: Space,
        slots: i64,
        name: &str,
    ) -> Result<ValueId> {
        self.alloc_with(shape, dtype, space, slots, vec![], name)
    }

    /// The same with what a backend adds.
    pub fn alloc_with(
        &mut self,
        shape: &[i64],
        dtype: &Dtype,
        space: Space,
        slots: i64,
        attributes: Vec<(&str, Arg)>,
        name: &str,
    ) -> Result<ValueId> {
        let args = vec![
            ints(shape),
            Arg::Dtype(dtype.clone()),
            Arg::Str(space.to_string()),
        ];
        let mut kwargs = none();
        // One tile needs no slots.
        if slots > 1 {
            kwargs.insert("num_slots".into(), Arg::Int(slots));
        }
        kwargs.extend(attributes.into_iter().map(|(name, arg)| (name.into(), arg)));
        let made = self.create_node(ops::ALLOC, args, kwargs, vec![], vec![], name)?;
        Ok(self[made].results[0])
    }

    /// The part of a buffer that takes `sizes` elements from `offsets` on,
    /// every `strides`th, without the dims `dropped`. All of it is the buffer
    /// itself.
    pub fn subview(
        &mut self,
        source: ValueId,
        offsets: Vec<Arg>,
        sizes: &[i64],
        strides: &[i64],
        dropped: &[usize],
    ) -> Result<ValueId> {
        let whole = sizes == self[source].typ.shape();
        if whole && dropped.is_empty() && offsets.iter().all(|at| *at == Arg::Int(0)) {
            return Ok(source);
        }
        let name = format!("{}_part", self[source].name);
        let args = vec![
            Arg::Value(source),
            Arg::List(offsets),
            ints(sizes),
            ints(strides),
        ];
        let mut kwargs = none();
        if !dropped.is_empty() {
            let dropped: Vec<_> = dropped.iter().map(|&dim| dim as i64).collect();
            kwargs.insert("squeeze_dim".into(), ints(&dropped));
        }
        let made = self.create_node(ops::SUBVIEW, args, kwargs, vec![], vec![], &name)?;
        Ok(self[made].results[0])
    }

    /// `count` elements of a buffer along `dim`, from `start` on.
    pub fn along(
        &mut self,
        source: ValueId,
        dim: usize,
        start: &Arg,
        count: i64,
    ) -> Result<ValueId> {
        let mut sizes = self[source].typ.shape().to_vec();
        let mut offsets = vec![Arg::Int(0); sizes.len()];
        (offsets[dim], sizes[dim]) = (start.clone(), count);
        let strides = vec![1; sizes.len()];
        self.subview(source, offsets, &sizes, &strides, &[])
    }

    /// One element of a buffer, with a dim for each of its own.
    pub fn element_at(&mut self, source: ValueId, place: Vec<Arg>) -> Result<ValueId> {
        let ones = vec![1; place.len()];
        self.subview(source, place, &ones, &ones, &[])
    }

    /// The elements of a buffer in another shape.
    pub fn reshaped(&mut self, source: ValueId, shape: &[i64]) -> Result<ValueId> {
        if self[source].typ.shape() == shape {
            return Ok(source);
        }
        let name = format!("{}_view", self[source].name);
        self.create_view(ops::VIEW, vec![Arg::Value(source), ints(shape)], &name)
    }

    /// Writes a number into every element of a buffer.
    pub fn fill_with(&mut self, dst: ValueId, value: i64) -> Result<()> {
        self.create_ours(ops::FILL, vec![Arg::Value(dst), Arg::Int(value)], "fill")?;
        Ok(())
    }

    /// Copies the block of `src` that starts at `offsets` into `dst`.
    pub fn load(
        &mut self,
        src: ValueId,
        dst: ValueId,
        offsets: Vec<Arg>,
        how: Vec<(&str, Arg)>,
    ) -> Result<()> {
        self.copy(ops::ASYNC_LOAD, src, dst, offsets, how)?;
        Ok(())
    }
    /// Copies `src` into the block of `dst` that starts at `offsets`.
    pub fn store(
        &mut self,
        src: ValueId,
        dst: ValueId,
        offsets: Vec<Arg>,
        how: Vec<(&str, Arg)>,
    ) -> Result<()> {
        self.copy(ops::ASYNC_STORE, src, dst, offsets, how)?;
        Ok(())
    }
    /// The one of both that `op` is.
    pub fn copy(
        &mut self,
        op: Target,
        src: ValueId,
        dst: ValueId,
        offsets: Vec<Arg>,
        how: Vec<(&str, Arg)>,
    ) -> Result<OpId> {
        let args = vec![Arg::Value(src), Arg::Value(dst), Arg::List(offsets)];
        let how = how.into_iter().map(|(name, arg)| (name.to_string(), arg));
        self.create_node(op, args, how.collect(), vec![], vec![], &named(op))
    }
}

/// Any other operation.
impl Module {
    /// Has the CPU compute an op into `outs`: the overload of it that writes
    /// its results there.
    pub fn compute_into(
        &mut self,
        op: Target,
        args: Vec<Arg>,
        mut kwargs: IndexMap<String, Arg>,
        outs: &[ValueId],
        name: &str,
    ) -> Result<()> {
        let Some(writing) = &op.schema().out else {
            return fail(format!("{op} has no form that writes into a buffer"));
        };
        let writing = Target::find(writing)?;
        let schema = writing.schema();
        kwargs.retain(|name, _| schema.position(name).is_some());
        let written = schema.arguments.iter().filter(|a| is_written(&a.alias));
        for (argument, &out) in written.zip(outs) {
            kwargs.insert(argument.name.clone(), Arg::Value(out));
        }
        let types = outs.iter().map(|&out| self[out].typ.as_tensor()).collect();
        self.create_node(writing, args, kwargs, vec![], types, name)?;
        Ok(())
    }

    /// Has the CPU read the one element of a buffer.
    pub fn read_number(&mut self, buffer: ValueId) -> Result<Arg> {
        let args = vec![Arg::Value(buffer)];
        let types = vec![Type::Index];
        let op = ops::LOCAL_SCALAR_DENSE;
        let made = self.create_node(op, args, none(), vec![], types, "number")?;
        Ok(Arg::Value(self[made].results[0]))
    }

    /// Makes an op of ours, which computes the types of its results.
    fn create_ours(&mut self, op: Target, args: Vec<Arg>, name: &str) -> Result<OpId> {
        self.create_node(op, args, none(), vec![], vec![], name)
    }
    /// Makes one that has one result, and returns that.
    fn create_one(&mut self, op: Target, args: Vec<Arg>, name: &str) -> Result<Arg> {
        let made = self.create_ours(op, args, name)?;
        Ok(Arg::Value(self[made].results[0]))
    }
}

pub fn ints(numbers: &[i64]) -> Arg {
    Arg::List(numbers.iter().map(|&n| Arg::Int(n)).collect())
}

pub fn values<'a>(values: impl IntoIterator<Item = &'a ValueId>) -> Arg {
    Arg::List(values.into_iter().map(|&v| Arg::Value(v)).collect())
}

fn none() -> IndexMap<String, Arg> {
    IndexMap::new()
}

/// What an op's operation is called: `add` for `arith.addi`.
fn named(op: Target) -> String {
    let name = op.to_string();
    let own = name.rsplit('.').next().unwrap_or(&name);
    own.trim_end_matches('i').to_string()
}
