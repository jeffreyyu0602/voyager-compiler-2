//! The messages of `voyager_ir.proto`, the only form of a program that runs, and
//! their text, `model.txt`.
pub mod pb {
    include!(concat!(env!("OUT_DIR"), "/voyager.rs"));
}

use pb::{
    argument::ArgType as A, operation::OpType, output::ResultType as Out, scalar_value::Value as V,
    *,
};
use prost::Message;
use prost_reflect::{DescriptorPool, DynamicMessage, Kind, MapKey, Value};
use std::fmt::Write;

impl ScalarValue {
    pub fn index(value: i64) -> Self {
        Self {
            value: Some(V::IntValue(value)),
            r#type: 0,
        }
    }
    pub fn named(name: &str, t: i32) -> Self {
        Self {
            value: Some(V::Node(name.into())),
            r#type: t,
        }
    }
    pub fn number(&self) -> Option<i64> {
        match self.value {
            Some(V::IntValue(v)) => Some(v),
            _ => None,
        }
    }
}
impl From<ScalarValue> for Argument {
    fn from(s: ScalarValue) -> Self {
        Self {
            arg_type: Some(A::Scalar(s)),
        }
    }
}
impl From<A> for Argument {
    fn from(arg_type: A) -> Self {
        Self {
            arg_type: Some(arg_type),
        }
    }
}
impl From<TensorBoxRef> for Argument {
    fn from(t: TensorBoxRef) -> Self {
        Self {
            arg_type: Some(A::TensorBox(t)),
        }
    }
}
impl Operation {
    pub fn new(name: &str, op: OpType) -> Self {
        Self {
            name: name.into(),
            op_type: Some(op),
            ..Default::default()
        }
    }
    pub fn cpu(name: &str, target: &str, args: &[(&str, Argument)]) -> Self {
        Self::new(
            name,
            OpType::Prim(PrimOp {
                name: name.into(),
                op: "cpu".into(),
                target: target.into(),
                kwargs: args
                    .iter()
                    .map(|(k, v)| (k.to_string(), v.clone()))
                    .collect(),
                ..Default::default()
            }),
        )
    }
    pub fn output(&mut self, name: &str, value: Out) {
        self.outputs.push(Output {
            name: name.into(),
            result_type: Some(value),
        });
    }
}

/// A float as Python prints it, with a sign and two digits in the exponent.
pub fn float_text(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_owned();
    }
    let text = format!("{v:?}");
    match text.split_once('e') {
        Some((digits, exponent)) => {
            format!("{digits}e{:+03}", exponent.parse::<i32>().unwrap())
        }
        None => text,
    }
}

fn print_value(out: &mut String, depth: usize, name: &str, kind: &Kind, v: &Value) {
    let indent = 2 * depth;
    match v {
        Value::Message(m) => {
            writeln!(out, "{:indent$}{name} {{", "").unwrap();
            for (field, value) in m.fields() {
                print_value(out, depth + 1, field.name(), &field.kind(), value)
            }
            writeln!(out, "{:indent$}}}", "").unwrap()
        }
        Value::List(l) => {
            for value in l {
                print_value(out, depth, name, kind, value)
            }
        }
        Value::Map(map) => {
            let mut keys: Vec<_> = map.keys().collect();
            keys.sort_unstable();
            for key in keys {
                let MapKey::String(k) = key else {
                    unreachable!()
                };
                writeln!(out, "{:indent$}{name} {{\n{:indent$}  key: {k:?}", "", "").unwrap();
                print_value(out, depth + 1, "value", kind, &map[key]);
                writeln!(out, "{:indent$}}}", "").unwrap()
            }
        }
        x => {
            write!(out, "{:indent$}{name}: ", "").unwrap();
            match x {
                Value::EnumNumber(i) => {
                    if let Kind::Enum(e) = kind {
                        out.push_str(e.get_value(*i).unwrap().name())
                    }
                }
                Value::Bool(b) => write!(out, "{b}").unwrap(),
                Value::I64(v) => write!(out, "{v}").unwrap(),
                Value::I32(v) => write!(out, "{v}").unwrap(),
                Value::U32(v) => write!(out, "{v}").unwrap(),
                Value::U64(v) => write!(out, "{v}").unwrap(),
                Value::String(s) => write!(out, "{s:?}").unwrap(),
                Value::F64(v) => out.push_str(&float_text(*v)),
                _ => unreachable!(),
            }
            out.push('\n')
        }
    }
}
pub fn text(model: &Model) -> Result<String, String> {
    let pool =
        DescriptorPool::decode(&include_bytes!(concat!(env!("OUT_DIR"), "/voyager.bin"))[..])
            .map_err(|e| e.to_string())?;
    let descriptor = pool.get_message_by_name("voyager.Model").unwrap();
    let mut out = String::new();
    // Convert one top-level operation at a time to keep memory bounded.
    let mut one = Model {
        inputs: model.inputs.clone(),
        parameters: model.parameters.clone(),
        outputs: model.outputs.clone(),
        ops: vec![],
    };
    for op in std::iter::once(None).chain(model.ops.iter().map(Some)) {
        if let Some(op) = op {
            one.ops.push(op.clone())
        }
        let message = DynamicMessage::decode(descriptor.clone(), one.encode_to_vec().as_slice())
            .map_err(|e| e.to_string())?;
        for (field, value) in message.fields() {
            print_value(&mut out, 0, field.name(), &field.kind(), value)
        }
        one.clear();
    }
    Ok(out)
}
