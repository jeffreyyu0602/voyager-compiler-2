//! The text of a module: an operation per line, in MLIR's form, with FX's
//! arguments.
use super::module::{Arg, Dtype, Error, Module, Operation, RegionId, Space, Type, ValueId};
use super::ops;
use std::fmt::{self, Display, Formatter};

/// A longer dispatch goes on in a second line.
const LONGEST_LINE: usize = 100;

impl Display for Module {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.write_region(f, self.body, "")
    }
}

/// The text of an operation, without what is in its regions.
pub fn line(module: &Module, operation: &Operation) -> String {
    module.head(operation).join(" ")
}

/// An argument, with its type if it is a value.
pub fn typed(module: &Module, arg: &Arg) -> String {
    match arg {
        Arg::Value(value) => module.declared(*value),
        _ => module.arg(arg),
    }
}

impl Module {
    fn write_region(&self, f: &mut Formatter<'_>, region: RegionId, indent: &str) -> fmt::Result {
        for &op in &self[region].operations {
            let operation = &self[op];
            let ends = matches!(operation.target, ops::YIELD | ops::SCF_YIELD);
            if ends && self.types_of(items(&operation.args[0])).is_empty() {
                // As in MLIR, a region that gives nothing just ends.
                continue;
            }
            let head = self.head(operation);
            let mut text = head.join(" ");
            if operation.target == ops::DISPATCH && indent.len() + text.len() > LONGEST_LINE {
                // The buffers, and below them what runs on them.
                let (buffers, rest) = head.split_at(3);
                text = format!("{}\n{indent}    {}", buffers.join(" "), rest.join(" "));
            }
            write!(f, "{indent}{text}")?;
            for (i, &inner) in operation.regions.iter().enumerate() {
                f.write_str(if i == 0 { " {\n" } else { " else {\n" })?;
                self.write_region(f, inner, &format!("{indent}  "))?;
                write!(f, "{indent}}}")?;
            }
            f.write_str("\n")?;
        }
        Ok(())
    }

    /// The text of an operation, in the parts that a line can break between.
    fn head(&self, operation: &Operation) -> Vec<String> {
        let target = operation.target;
        let given = |name: &str| {
            let place = target.schema().position(name);
            let by_place = place.and_then(|i| operation.args.get(i));
            by_place.or_else(|| operation.kwargs.get(name))
        };
        let shown = |name| given(name).map_or(String::new(), |arg| self.arg(arg));
        let listed = |name| given(name).map_or(&[][..], items);
        // One that is not made yet has no results, and may lack its region.
        let region = operation.regions.first().map(|&region| &self[region]);
        let inputs = region.map_or(&[][..], |region| &region.arguments);
        let types: Vec<_> = operation
            .results
            .iter()
            .map(|&v| self[v].typ.clone())
            .collect();
        let mut head = vec![match types.len() {
            0 => target.to_string(),
            1 => format!("%{} = {target}", operation.name),
            several => format!("%{}:{several} = {target}", operation.name),
        }];
        match target {
            ops::FUNC => {
                let inputs: Vec<_> = inputs.iter().map(|&v| self.declared(v)).collect();
                let end = region.and_then(|region| region.operations.last());
                let outputs = end
                    .and_then(|&end| self[end].args.first())
                    .map_or(&[][..], items);
                let outputs = arrow(&self.types_of(outputs));
                head.push(format!(
                    "@{}({}){outputs}",
                    shown("name"),
                    inputs.join(", ")
                ));
            }
            ops::RETURN | ops::YIELD | ops::SCF_YIELD => match listed("values") {
                [] => {}
                values => head.push(self.args(values).join(", ")),
            },
            ops::FOR => {
                let (step, inner) = match inputs.split_first() {
                    Some((&step, inner)) => (self.name(step), inner),
                    None => (String::new(), inputs),
                };
                let (from, to, by) = (shown("lower"), shown("upper"), shown("step"));
                head.push(format!("{step} = {from} to {to} step {by}"));
                let carried = listed("init_args");
                if !carried.is_empty() {
                    let types = arrow(&self.types_of(carried));
                    head.push(format!("iter_args({}){types}", self.bound(inner, carried)));
                }
            }
            ops::IF => head.push(shown("condition") + &arrow(&types)),
            ops::KERNEL => {}
            ops::DISPATCH => {
                head.push(format!("ins({})", self.bound(inputs, listed("ins"))));
                head.push(format!("outs({})", self.args(listed("outs")).join(", ")));
                if !listed("mapping").is_empty() {
                    head.push(format!("mapping={}", self.mapping(listed("mapping"))));
                }
                let scratch = listed("scratch").iter();
                let scratch: Vec<_> = scratch.map(|s| self.args(items(s)).join(": ")).collect();
                if !scratch.is_empty() {
                    head.push(format!("scratch=[{}]", scratch.join(", ")));
                }
                let waits = listed("waits")
                    .iter()
                    .map(|wait| match &self.args(items(wait))[..] {
                        [unit, counter, number] => format!("{unit}: {counter} >= {number}"),
                        other => other.join(", "),
                    });
                let waits: Vec<_> = waits.collect();
                if !waits.is_empty() {
                    head.push(format!("waits=[{}]", waits.join(", ")));
                }
                if given("post").is_some_and(|post| *post != Arg::None) {
                    head.push(format!("post={}", shown("post")));
                }
                // What a dialect adds.
                let own = operation.kwargs.iter();
                let own = own.filter(|(name, _)| name.contains('.'));
                head.extend(own.map(|(name, arg)| format!("{name}={}", self.arg(arg))));
            }
            _ => {
                if target == ops::GET_ATTR {
                    head.push(shown("target"));
                } else {
                    let mut args = self.args(&operation.args);
                    let kwargs = operation.kwargs.iter();
                    args.extend(kwargs.map(|(name, arg)| format!("{name}={}", self.arg(arg))));
                    head[0] += &format!("({})", args.join(", "));
                }
                // A number needs no type, and an alloc without slots says it.
                let has_slots = operation.arg("num_slots").is_ok_and(|slots: i64| slots > 0);
                let is_plain = |typ: &Type| match typ {
                    Type::Index | Type::Bool => true,
                    _ => target == ops::ALLOC && !has_slots,
                };
                if !types.iter().all(is_plain) {
                    let types: Vec<_> = types.iter().map(ToString::to_string).collect();
                    head.push(format!(": {}", types.join(", ")));
                }
            }
        }
        head
    }

    /// `%a = %x, %b = %y`: what a region is given, as it calls it.
    fn bound(&self, inner: &[ValueId], outer: &[Arg]) -> String {
        let pairs = inner.iter().zip(outer);
        let pairs =
            pairs.map(|(&inner, outer)| format!("{} = {}", self.name(inner), self.arg(outer)));
        pairs.collect::<Vec<_>>().join(", ")
    }

    /// `{rows 64 | inputs 4, features 8}`: the loops of each level.
    fn mapping(&self, levels: &[Arg]) -> String {
        let levels = levels.iter().map(|level| {
            let loops = items(level).iter().map(|l| self.args(items(l)).join(" "));
            loops.collect::<Vec<_>>().join(", ")
        });
        format!("{{{}}}", levels.collect::<Vec<_>>().join(" | "))
    }

    fn name(&self, value: ValueId) -> String {
        format!("%{}", self[value].name)
    }

    fn declared(&self, value: ValueId) -> String {
        format!("{}: {}", self.name(value), self[value].typ)
    }

    fn args(&self, args: &[Arg]) -> Vec<String> {
        args.iter().map(|arg| self.arg(arg)).collect()
    }

    fn arg(&self, arg: &Arg) -> String {
        match arg {
            Arg::Value(value) => self.name(*value),
            Arg::None => "None".into(),
            Arg::Bool(true) => "True".into(),
            Arg::Bool(false) => "False".into(),
            Arg::Int(n) => n.to_string(),
            Arg::Float(x) => format!("{x:?}"),
            // Quotes only where they are needed: `array`, but `"xc,ck->xk"`.
            Arg::Str(text) if is_word(text) => text.clone(),
            Arg::Str(text) => format!("{text:?}"),
            Arg::Dtype(dtype) => dtype.to_string(),
            Arg::List(items) => format!("[{}]", self.args(items).join(", ")),
        }
    }
}

fn items(arg: &Arg) -> &[Arg] {
    match arg {
        Arg::List(items) => items,
        _ => &[],
    }
}

fn is_word(text: &str) -> bool {
    let letters = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.';
    let is_constant = ["None", "True", "False"].contains(&text);
    !is_constant && text.starts_with(|c: char| !c.is_ascii_digit()) && text.chars().all(letters)
}

/// ` -> index`, or several in parentheses.
fn arrow(types: &[Type]) -> String {
    let listed: Vec<_> = types.iter().map(ToString::to_string).collect();
    match &listed[..] {
        [] => String::new(),
        [one] => format!(" -> {one}"),
        several => format!(" -> ({})", several.join(", ")),
    }
}

impl Display for Type {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let dims: String = self.shape().iter().map(|n| format!("{n}x")).collect();
        match self {
            Self::Tensor { dtype, .. } => write!(f, "tensor<{dims}{dtype}>"),
            Self::Memref {
                dtype,
                space,
                layout,
                ..
            } => {
                write!(f, "memref<{dims}{dtype}, {space}")?;
                if let Some(layout) = layout {
                    let offset = layout.offset.map_or("?".into(), |n| n.to_string());
                    write!(f, ", strides {:?}, offset {offset}", layout.strides)?;
                }
                f.write_str(">")
            }
            Self::Index => f.write_str("index"),
            Self::Bool => f.write_str("bool"),
        }
    }
}

/// PyTorch's floats have MLIR's names, any other dtype its own.
impl Display for Dtype {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match &*self.0 {
            "float64" => "f64",
            "float32" => "f32",
            "float16" => "f16",
            "bfloat16" => "bf16",
            name => name,
        })
    }
}

impl Display for Space {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Dram => "dram",
            Self::Scratchpad => "scratchpad",
            Self::Register => "register",
            Self::Immediate => "immediate",
            Self::Own(name) => name,
        })
    }
}

impl Display for Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason)
    }
}
