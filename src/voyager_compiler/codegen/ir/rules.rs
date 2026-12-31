//! The rules of our own ops, one function each: what must hold of an operation
//! beyond its schema, and the types of its results.
use super::module::{
    fail, Arg, Dtype, Layout, Module, Operation, RegionId, Result, Space, Type, ValueId,
};
use super::ops::{self, Target};
use super::views::layout_of;

/// Checks an operation and computes the types of its results.
pub type Rule = fn(&Module, &Operation) -> Result<Vec<Type>>;

const PREDICATES: [&str; 6] = ["eq", "ne", "slt", "sle", "sgt", "sge"];
const SPACES: [Space; 4] = [
    Space::Dram,
    Space::Scratchpad,
    Space::Register,
    Space::Immediate,
];

// ---- func and scf -----------------------------------------------------------

pub fn func(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    given_at_end(module, op.regions[0], ops::RETURN)?;
    Ok(vec![])
}

/// Of a `yield` too: what it gives is checked with the operation around it.
pub fn no_results(_: &Module, _: &Operation) -> Result<Vec<Type>> {
    Ok(vec![])
}

/// The region is given the step and what the loop carries, and yields what the
/// loop carries to the next step.
pub fn scf_for(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    if matches!(op.arg::<&Arg>("step")?, Arg::Int(step) if *step <= 0) {
        return fail("a loop steps forward");
    }
    let carried = module.types_of(op.arg::<Vec<&Arg>>("init_args")?);
    let given = arguments(module, op.regions[0]);
    let Some((Type::Index, given)) = given.split_first() else {
        return fail("its region is given the step first");
    };
    same("its region is given", given, "it starts with", &carried)?;
    let next = given_at_end(module, op.regions[0], ops::SCF_YIELD)?;
    same("its region yields", &next, "it carries", &carried)?;
    Ok(carried)
}

pub fn scf_if(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    let mut branches = vec![];
    for &region in &op.regions {
        same(
            "its region is given",
            &arguments(module, region),
            "it gives",
            &[],
        )?;
        branches.push(given_at_end(module, region, ops::SCF_YIELD)?);
    }
    let otherwise = branches.get(1).cloned().unwrap_or_default();
    let results = branches.swap_remove(0);
    same("one branch yields", &results, "the other", &otherwise)?;
    Ok(results)
}

// ---- arith and get_attr -----------------------------------------------------

pub fn index(_: &Module, _: &Operation) -> Result<Vec<Type>> {
    Ok(vec![Type::Index])
}

pub fn condition(_: &Module, _: &Operation) -> Result<Vec<Type>> {
    Ok(vec![Type::Bool])
}

/// Languages disagree on the quotient and remainder of a negative number, so
/// the program never asks for one.
pub fn division(_: &Module, op: &Operation) -> Result<Vec<Type>> {
    let (lhs, rhs): (&Arg, &Arg) = (op.arg("lhs")?, op.arg("rhs")?);
    if matches!(lhs, Arg::Int(n) if *n < 0) || matches!(rhs, Arg::Int(n) if *n <= 0) {
        return fail("it never sees a negative number, nor divides by 0");
    }
    Ok(vec![Type::Index])
}

pub fn cmpi(_: &Module, op: &Operation) -> Result<Vec<Type>> {
    match PREDICATES.contains(&op.arg("predicate")?) {
        true => Ok(vec![Type::Bool]),
        false => fail(format!("its predicate is one of {PREDICATES:?}")),
    }
}

pub fn select(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    let yes = module.types_of([op.arg("true_value")?]);
    let no = module.types_of([op.arg("false_value")?]);
    same("one value is", &yes, "the other", &no)?;
    Ok(yes)
}

pub fn get_attr(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    match module.parameters().get(op.arg::<&str>("target")?) {
        Some(parameter) => Ok(vec![parameter.typ.clone()]),
        None => fail("the model has no such parameter"),
    }
}

// ---- voyager ----------------------------------------------------------------

pub fn kernel(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    same(
        "its region is given",
        &arguments(module, op.regions[0]),
        "it gives",
        &[],
    )?;
    let results = given_at_end(module, op.regions[0], ops::YIELD)?;
    match results
        .iter()
        .find(|typ| !matches!(typ, Type::Tensor { .. }))
    {
        Some(typ) => fail(format!("a kernel gives tensors, not {typ}")),
        None => Ok(results),
    }
}

/// The region is given a tensor for each buffer of `ins`, and yields one for
/// each buffer of `outs`. It reads no other buffer, so `ins` tells all that the
/// units read. No unit reads DRAM: these lie on the chip, or its instructions hold them.
pub fn dispatch(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    let tensors = |name| -> Result<Vec<Type>> {
        let buffers: Vec<ValueId> = op.arg(name)?;
        let tensors = buffers.into_iter().map(|v| {
            memref(module, v, name)?;
            Ok(module[v].typ.as_tensor())
        });
        tensors.collect()
    };
    let region = op.regions[0];
    same(
        "its region is given",
        &arguments(module, region),
        "ins are",
        &tensors("ins")?,
    )?;
    let results = given_at_end(module, region, ops::YIELD)?;
    same("its region yields", &results, "outs are", &tensors("outs")?)?;
    let read = op.arg::<Vec<ValueId>>("ins")?.into_iter();
    for (buffer, &tensor) in read.zip(&module[region].arguments) {
        let mut readers = module[tensor].users.iter();
        let is_table = readers.all(|&reader| module[reader].is_table(tensor));
        if !is_table && module[buffer].typ.space() == Some(Space::Dram) {
            let name = &module[buffer].name;
            return fail(format!("it reads %{name}, which lies in DRAM"));
        }
    }
    for inner in module.walk(region) {
        for value in module[inner].all_input_values() {
            if let Type::Memref { .. } = module[value].typ {
                return fail(format!(
                    "it reads %{}, which is not in ins",
                    module[value].name
                ));
            }
        }
    }

    for (_, counter, _) in op.arg::<Vec<(&str, ValueId, &Arg)>>("waits")? {
        is_counter(module, counter)?;
    }
    if let Some(post) = op.arg("post")? {
        is_counter(module, post)?;
    }
    for (_, buffer) in op.arg::<Vec<(&str, ValueId)>>("scratch")? {
        memref(module, buffer, "scratch")?;
    }
    Ok(vec![])
}

/// With slots, the memref has one more dim in front.
pub fn alloc(_: &Module, op: &Operation) -> Result<Vec<Type>> {
    let mut shape: Vec<i64> = op.arg("size")?;
    let slots: i64 = op.arg("num_slots")?;
    let name: &str = op.arg("space")?;
    // In DRAM it can be a result that its op does not give, which has no elements.
    let fewest = i64::from(name != Space::Dram.to_string());
    if shape.iter().any(|&n| n < fewest) || slots < 0 {
        return fail("its sizes are positive");
    }
    if slots > 0 {
        shape.insert(0, slots);
    }
    let own = crate::DIALECTS.iter().flat_map(|dialect| dialect.spaces);
    let mut spaces = SPACES.iter().chain(own);
    let Some(&space) = spaces.find(|space| space.to_string() == name) else {
        return fail(format!("{name} is no memory space"));
    };
    let dtype = op.arg::<&Dtype>("dtype")?.clone();
    Ok(vec![Type::Memref {
        shape,
        dtype,
        space,
        layout: None,
    }])
}

/// `offsets`, `sizes` and `strides` have a number for each dim of the source;
/// `squeeze_dim` names dims of one element that the result leaves out.
pub fn subview(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    let source: ValueId = op.arg("source")?;
    let (whole, dtype, space, _) = memref(module, source, "source")?;
    let source = &module[source].typ;
    let offsets: Vec<&Arg> = op.arg("offsets")?;
    let sizes: Vec<i64> = op.arg("sizes")?;
    let steps: Vec<i64> = op.arg("strides")?;
    let dropped: Vec<i64> = op.arg("squeeze_dim")?;
    if [offsets.len(), sizes.len(), steps.len()] != [whole.len(); 3] {
        return fail(format!("it has a number for each dim of {source}"));
    }
    let Layout {
        strides: pitch,
        mut offset,
    } = layout_of(source);
    let (mut shape, mut strides) = (vec![], vec![]);
    for (dim, &size) in sizes.iter().enumerate() {
        let start = match offsets[dim] {
            Arg::Int(start) => Some(*start),
            _ => None,
        };
        // A computed offset is checked as if it were 0.
        let first = start.unwrap_or(0);
        let last = first + (size - 1) * steps[dim];
        if first < 0 || size < 1 || steps[dim] < 1 || last >= whole[dim] {
            return fail(format!("it reaches outside dim {dim} of {source}"));
        }
        offset = offset.zip(start).map(|(at, start)| at + start * pitch[dim]);
        if !dropped.contains(&(dim as i64)) {
            shape.push(size);
            strides.push(steps[dim] * pitch[dim]);
        } else if size != 1 {
            return fail(format!(
                "it leaves out dim {dim}, which has {size} elements"
            ));
        }
    }
    Ok(vec![Type::Memref {
        shape,
        dtype: dtype.clone(),
        space,
        layout: Some(Layout { strides, offset }),
    }])
}

pub fn async_load(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    let offsets: Vec<&Arg> = op.arg("offsets")?;
    let padding: Option<Vec<&Arg>> = op.arg("padding")?;
    let is_padded = padding.is_some();
    if padding.is_some_and(|padding| padding.len() != offsets.len()) {
        return fail("padding has a number for each dim of src");
    }
    if is_padded && op.arg::<Option<Vec<&Arg>>>("count")?.is_some() {
        return fail("a padded load moves all that lies in src, not a count");
    }
    copy(module, op, Space::Dram, Space::Scratchpad, "a load")
}

pub fn async_store(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    copy(module, op, Space::Scratchpad, Space::Dram, "a store")
}

/// Copies a block of a buffer in DRAM into a tile, or back. `offsets` and
/// `count` have a number for each dim of the buffer; dim `i` of the tile is dim
/// `permutation[i]` of the block.
fn copy(module: &Module, op: &Operation, from: Space, to: Space, what: &str) -> Result<Vec<Type>> {
    let (src, dst): (ValueId, ValueId) = (op.arg("src")?, op.arg("dst")?);
    let (read, read_dtype, source, _) = memref(module, src, "src")?;
    let (written, written_dtype, target, _) = memref(module, dst, "dst")?;
    let (src, dst) = (&module[src].typ, &module[dst].typ);
    if (source, target) != (from, to) || read_dtype != written_dtype {
        return fail(format!(
            "{what} goes from {from} to {to} and keeps the dtype, not from {src} to {dst}"
        ));
    }
    let rank = read.len();
    let offsets: Vec<&Arg> = op.arg("offsets")?;
    let count: Option<Vec<&Arg>> = op.arg("count")?;
    let count = count.map_or(rank, |count| count.len());
    if [written.len(), offsets.len(), count] != [rank; 3] {
        return fail(format!(
            "offsets and count have a number for each dim of {src} and {dst}"
        ));
    }
    if let Some(mut order) = op.arg::<Option<Vec<i64>>>("permutation")? {
        order.sort();
        if !order.into_iter().eq(0..rank as i64) {
            return fail("permutation has each dim once");
        }
    }
    if let Some(counter) = op.arg("counter")? {
        is_counter(module, counter)?;
    }
    Ok(vec![])
}

pub fn async_wait(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    is_counter(module, op.arg("counter")?)?;
    Ok(vec![])
}

pub fn fill(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    memref(module, op.arg("dst")?, "dst")?;
    Ok(vec![])
}

/// One index for each loop of `basis`, the last one the fastest.
pub fn delinearize_index(_: &Module, op: &Operation) -> Result<Vec<Type>> {
    let basis: Vec<i64> = op.arg("basis")?;
    match basis.iter().all(|&n| n > 0) {
        true => Ok(vec![Type::Index; basis.len()]),
        false => fail("each loop of basis has a step"),
    }
}

// ---- What several of them ask -----------------------------------------------

fn arguments(module: &Module, region: RegionId) -> Vec<Type> {
    let arguments = module[region].arguments.iter();
    arguments.map(|&v| module[v].typ.clone()).collect()
}

/// The types of what the `end` of a region gives.
fn given_at_end(module: &Module, region: RegionId, end: Target) -> Result<Vec<Type>> {
    match module[region].operations.last().map(|&last| &module[last]) {
        Some(last) if last.target == end => Ok(module.types_of(last.arg::<Vec<&Arg>>("values")?)),
        _ => fail(format!("its region ends with {end}")),
    }
}

fn same(what: &str, types: &[Type], other_what: &str, others: &[Type]) -> Result<()> {
    if types == others {
        return Ok(());
    }
    let listed = |types: &[Type]| {
        let types: Vec<_> = types.iter().map(ToString::to_string).collect();
        types.join(", ")
    };
    let (types, others) = (listed(types), listed(others));
    fail(format!("{what} ({types}), {other_what} ({others})"))
}

/// The shape, dtype, space and layout of the memref given as argument `name`.
fn memref<'a>(
    module: &'a Module,
    value: ValueId,
    name: &str,
) -> Result<(&'a [i64], &'a Dtype, Space, &'a Option<Layout>)> {
    match &module[value].typ {
        Type::Memref {
            shape,
            dtype,
            space,
            layout,
        } => Ok((shape, dtype, *space, layout)),
        typ => fail(format!("{name} is a memref, not {typ}")),
    }
}

fn is_counter(module: &Module, value: ValueId) -> Result<()> {
    match memref(module, value, "a counter")? {
        ([], _, Space::Register, _) => Ok(()),
        _ => fail(format!(
            "a counter is one number in a register, not {}",
            module[value].typ
        )),
    }
}
