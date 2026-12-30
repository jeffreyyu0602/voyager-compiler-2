//! The numbers the CPU computes while a module runs: steps, offsets, slots,
//! counts and conditions.
use super::module::{fail, Arg, Module, OpId, Operation, RegionId, Result, Source, Type, ValueId};
use super::ops;
use super::views::{is_view, layout_of};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Number {
    Index(i64),
    Bool(bool),
}
use Number::{Bool, Index};

impl Number {
    pub fn index(self) -> Result<i64> {
        match self {
            Index(index) => Ok(index),
            Bool(_) => fail("it is no index"),
        }
    }

    pub fn holds(self) -> Result<bool> {
        match self {
            Bool(holds) => Ok(holds),
            Index(_) => fail("it is no condition"),
        }
    }
}

/// Whether an op does nothing but compute numbers from numbers.
pub fn is_arithmetic(op: &Operation) -> bool {
    matches!(
        op.target,
        ops::ADDI
            | ops::SUBI
            | ops::MULI
            | ops::DIVSI
            | ops::REMSI
            | ops::CMPI
            | ops::ANDI
            | ops::ORI
            | ops::SELECT
            | ops::DELINEARIZE_INDEX
    )
}

/// Puts what an `arith` op or a `delinearize_index` gives behind `made`. False if
/// `number`, which tells what an argument is, does not know one, and for any
/// other op.
pub fn compute(
    op: &Operation,
    number: impl Fn(&Arg) -> Result<Option<Number>>,
    made: &mut Vec<Number>,
) -> Result<bool> {
    // By place: a lookup by name takes longer than what is computed here.
    let given = |place: usize| match op.args.get(place) {
        Some(arg) => number(arg),
        None => fail(format!("{} lacks an argument", op.target)),
    };
    // Both operands of an op on two.
    let both = |first| Ok((given(first)?, given(first + 1)?));
    let indices = |first| match both(first)? {
        (Some(lhs), Some(rhs)) => Ok(Some((lhs.index()?, rhs.index()?))),
        _ => Ok(None),
    };
    // Languages do not agree on what a negative number divides to.
    let is_divided = |index: i64| match index {
        index if index < 0 => fail(format!("it divides {index}")),
        index => Ok(index),
    };
    let number = match op.target {
        ops::ADDI => indices(0)?.map(|(lhs, rhs)| Index(lhs + rhs)),
        ops::SUBI => indices(0)?.map(|(lhs, rhs)| Index(lhs - rhs)),
        ops::MULI => indices(0)?.map(|(lhs, rhs)| Index(lhs * rhs)),
        ops::DIVSI | ops::REMSI => match indices(0)? {
            None => None,
            Some((_, 0)) => return fail("it divides by 0"),
            Some((lhs, rhs)) => {
                let (lhs, rhs) = (is_divided(lhs)?, is_divided(rhs)?);
                Some(Index(match op.target {
                    ops::DIVSI => lhs / rhs,
                    _ => lhs % rhs,
                }))
            }
        },
        ops::CMPI => match indices(1)? {
            None => None,
            Some((lhs, rhs)) => Some(Bool(match op.arg("predicate")? {
                "eq" => lhs == rhs,
                "ne" => lhs != rhs,
                "slt" => lhs < rhs,
                "sle" => lhs <= rhs,
                "sgt" => lhs > rhs,
                _ => lhs >= rhs,
            })),
        },
        ops::ANDI | ops::ORI => match both(0)? {
            (Some(lhs), Some(rhs)) => {
                let (lhs, rhs) = (lhs.holds()?, rhs.holds()?);
                Some(Bool(match op.target {
                    ops::ANDI => lhs && rhs,
                    _ => lhs || rhs,
                }))
            }
            _ => None,
        },
        ops::SELECT => match given(0)? {
            None => None,
            Some(condition) => match condition.holds()? {
                true => given(1)?,
                false => given(2)?,
            },
        },
        ops::DELINEARIZE_INDEX => {
            let Some(linear) = given(0)? else {
                return Ok(false);
            };
            let mut rest = is_divided(linear.index()?)?;
            let first = made.len();
            for length in op.arg::<Vec<i64>>("basis")?.into_iter().rev() {
                made.push(Index(rest % length));
                rest /= length;
            }
            made[first..].reverse();
            return Ok(true);
        }
        _ => None,
    };
    made.extend(number);
    Ok(number.is_some())
}

/// The number of each value, while a pass follows a module without its tensors.
/// One that follows from what a tensor holds is not known.
#[derive(Clone, Default)]
pub struct Numbers {
    known: Vec<Option<Number>>,
    /// What an operation gives, until it is told apart by its results.
    made: Vec<Number>,
}

impl Numbers {
    /// None if it is not known.
    pub fn get(&self, arg: &Arg) -> Result<Option<Number>> {
        match arg {
            Arg::Int(index) => Ok(Some(Index(*index))),
            Arg::Bool(holds) => Ok(Some(Bool(*holds))),
            Arg::Value(value) => Ok(self.known.get(value.index()).copied().flatten()),
            _ => fail("it is no number"),
        }
    }

    /// An error if it is not known.
    pub fn index(&self, arg: &Arg) -> Result<i64> {
        match self.get(arg)? {
            Some(number) => number.index(),
            None => fail("a number follows from what a tensor holds"),
        }
    }

    pub fn set(&mut self, value: ValueId, number: Option<Number>) {
        if self.known.len() <= value.index() {
            self.known.resize(value.index() + 1, None);
        }
        self.known[value.index()] = number;
    }

    /// Computes the results of `op`, where they are numbers.
    pub fn compute(&mut self, module: &Module, op: OpId) -> Result<()> {
        let operation = &module[op];
        let is_number = |v: &ValueId| matches!(module[*v].typ, Type::Index | Type::Bool);
        if !operation.results.iter().any(is_number) {
            return Ok(());
        }
        let mut made = std::mem::take(&mut self.made);
        made.clear();
        let is_known = compute(operation, |arg| self.get(arg), &mut made)?;
        for (i, &result) in operation.results.iter().enumerate() {
            self.set(result, is_known.then(|| made[i]));
        }
        self.made = made;
        Ok(())
    }

    /// Has a loop whose end only a run knows end behind the most steps there can be.
    pub fn end_last(&mut self, op: &Operation) -> Result<()> {
        if let Arg::Value(upper) = op.arg::<&Arg>("upper")? {
            self.set(*upper, Some(Index(most(op)?)));
        }
        Ok(())
    }

    /// Follows the CPU through a region. `at` is told each operation in it that
    /// runs, ahead of it. Where a condition is not known, both its branches run.
    pub fn follow(
        &mut self,
        module: &Module,
        region: RegionId,
        at: &mut impl FnMut(OpId, &Self) -> Result<()>,
    ) -> Result<()> {
        for &op in &module[region].operations {
            at(op, self)?;
            let operation = &module[op];
            match operation.target {
                ops::FUNC | ops::KERNEL => self.follow(module, operation.regions[0], at)?,
                ops::FOR => {
                    let body = operation.regions[0];
                    let (step, carried) = split(&module[body].arguments)?;
                    self.bind(carried, &operation.arg::<Vec<&Arg>>("init_args")?)?;
                    for index in steps(operation)? {
                        self.set(step, Some(Index(index)));
                        self.follow(module, body, at)?;
                        self.bind(carried, &given_at_end(module, body)?)?;
                    }
                    // It can end ahead of the last step that it is followed to.
                    let is_known = matches!(operation.arg::<&Arg>("upper")?, Arg::Int(_));
                    for (&result, &last) in operation.results.iter().zip(carried) {
                        let last = self.get(&Arg::Value(last))?;
                        self.set(result, last.filter(|_| is_known));
                    }
                }
                ops::IF => {
                    let condition = self.get(operation.arg("condition")?)?;
                    let mut given: Option<Vec<Option<Number>>> = None;
                    for (i, &branch) in operation.regions.iter().enumerate() {
                        if condition.is_some_and(|holds| holds != Bool(i == 0)) {
                            continue;
                        }
                        self.follow(module, branch, at)?;
                        let gives = given_at_end(module, branch)?;
                        let gives = gives.into_iter().map(|arg| self.get(arg));
                        let gives: Vec<_> = gives.collect::<Result<_>>()?;
                        // Known only where both branches agree.
                        given = Some(match given {
                            None => gives,
                            Some(other) => {
                                let both = other.into_iter().zip(gives);
                                both.map(|(a, b)| a.filter(|_| a == b)).collect()
                            }
                        });
                    }
                    for (&result, number) in operation.results.iter().zip(given.iter().flatten()) {
                        self.set(result, *number);
                    }
                }
                _ => self.compute(module, op)?,
            }
        }
        Ok(())
    }

    /// Has values be what these arguments are, all at once.
    pub fn bind(&mut self, values: &[ValueId], args: &[&Arg]) -> Result<()> {
        let numbers = args.iter().map(|arg| self.get(arg));
        let numbers: Vec<_> = numbers.collect::<Result<_>>()?;
        for (&value, number) in values.iter().zip(numbers) {
            self.set(value, number);
        }
        Ok(())
    }

    /// How many elements into its buffer a part of it starts.
    pub fn offset(&self, module: &Module, part: ValueId) -> Result<i64> {
        let layout = layout_of(&module[part].typ);
        let maker = match (layout.offset, module[part].source) {
            (Some(offset), _) => return Ok(offset),
            (None, Source::Result(maker)) => &module[maker],
            (None, Source::Argument(_)) => return fail("nobody computes where it starts"),
        };
        let source = maker.all_input_values()[0];
        let (shape, pitch) = (module[source].typ.shape(), layout_of(&module[source].typ));
        let mut offset = self.offset(module, source)?;
        // Which dims it starts in, and at which element of each.
        let starts: Vec<(i64, &Arg)> = match maker.target {
            ops::SUBVIEW => (0..).zip(maker.arg::<Vec<&Arg>>("offsets")?).collect(),
            ops::SELECT_INT => vec![(maker.arg("dim")?, maker.arg("index")?)],
            ops::SLICE => {
                let (dim, start) = (maker.arg("dim")?, maker.arg::<Option<&Arg>>("start")?);
                start.map(|start| (dim, start)).into_iter().collect()
            }
            target if is_view(target) => vec![],
            target => return fail(format!("{target} tells no place in a buffer")),
        };
        for (dim, start) in starts {
            // PyTorch counts a negative dim or start from the end.
            let from_end = |n: i64, size: i64| if n < 0 { n + size } else { n };
            let dim = from_end(dim, shape.len() as i64) as usize;
            offset += from_end(self.index(start)?, shape[dim]) * pitch.strides[dim];
        }
        Ok(offset)
    }
}

/// The steps of a loop whose bounds are constants, as those of a nest are.
pub fn steps(op: &Operation) -> Result<impl Iterator<Item = i64>> {
    let (lower, upper): (i64, i64) = (op.arg("lower")?, most(op)?);
    let step: i64 = op.arg("step")?;
    Ok((lower..upper).step_by(step as usize))
}

/// Where a loop ends at the latest.
fn most(op: &Operation) -> Result<i64> {
    match (op.arg("upper")?, op.arg("most")?) {
        (&Arg::Int(upper), _) | (_, Some(upper)) => Ok(upper),
        _ => fail("a loop that can take any number of steps"),
    }
}

/// The largest value of a number that the indices of loops give, all from 0 on, where the
/// operation `at` runs. None for any other number.
pub fn largest(module: &Module, number: &Arg, at: OpId) -> Option<i64> {
    let value = match number {
        Arg::Int(number) => return (*number >= 0).then_some(*number),
        Arg::Value(value) => *value,
        _ => return None,
    };
    let most = match module[value].source {
        Source::Argument(region) => {
            let around = &module[module[region].parent?];
            let is_index = module[region].arguments[0] == value;
            let is_index = around.target == ops::FOR && is_index;
            is_index.then(|| steps(around).ok()?.last())??
        }
        Source::Result(op) => largest_of(module, &module[op], value, at)?,
    };
    Some(below(module, value, at).map_or(most, |bound| most.min(bound - 1)))
}

/// The largest value of a result of an op.
fn largest_of(module: &Module, op: &Operation, result: ValueId, at: OpId) -> Option<i64> {
    if op.target == ops::DELINEARIZE_INDEX {
        let nth = op.results.iter().position(|&own| own == result)?;
        let basis: Vec<i64> = op.arg("basis").ok()?;
        return Some(basis[nth] - 1);
    }
    let of = |name| largest(module, op.arg::<&Arg>(name).ok()?, at);
    match op.target {
        ops::ADDI => Some(of("lhs")? + of("rhs")?),
        ops::MULI => Some(of("lhs")? * of("rhs")?),
        ops::DIVSI => Some(of("lhs")? / op.arg::<i64>("rhs").ok()?),
        ops::REMSI => Some(of("lhs")?.min(op.arg::<i64>("rhs").ok()? - 1)),
        _ => None,
    }
}

/// What a value is less than by the conditions around an operation, as the number of the next
/// step is where its tiles are loaded ahead.
fn below(module: &Module, value: ValueId, at: OpId) -> Option<i64> {
    let mut region = module[at].parent;
    let mut bounds = vec![];
    while let Some(around) = module[region].parent {
        let own = &module[around];
        if own.target == ops::IF && own.regions[0] == region {
            let mut holds: Vec<&Arg> = own.arg("condition").into_iter().collect();
            while let Some(Arg::Value(condition)) = holds.pop() {
                let Some(op) = module.maker(*condition).map(|op| &module[op]) else {
                    continue;
                };
                match (op.target, &op.args[..]) {
                    (ops::ANDI, both) => holds.extend(both),
                    (ops::CMPI, [Arg::Str(test), Arg::Value(less), Arg::Int(bound)])
                        if test == "slt" && *less == value =>
                    {
                        bounds.push(*bound);
                    }
                    _ => {}
                }
            }
        }
        region = own.parent;
    }
    bounds.into_iter().min()
}

/// What a region gives to the operation around it.
pub fn given_at_end(module: &Module, region: RegionId) -> Result<Vec<&Arg>> {
    match module[region].operations.last() {
        Some(&end) => module[end].arg("values"),
        None => fail("a region ends with a yield"),
    }
}

/// The step of a loop, and what it carries.
pub fn split(arguments: &[ValueId]) -> Result<(ValueId, &[ValueId])> {
    match arguments.split_first() {
        Some((&step, carried)) => Ok((step, carried)),
        None => fail("a loop is given its step"),
    }
}
