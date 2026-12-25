//! What the Operations report says of each dispatch. Dispatches run at the
//! stamped (or measured) pass price, regardless of the ideal cycles here.

// Image stems use the input controller's replication mode. The ResNet
// stem takes whole 16x16 tiles, the ViT stem any number of patches.
fn replicated(
    ic: i64,
    oc: i64,
    kernel: i64,
    batch: i64,
    h: i64,
    w: i64,
    features: i64,
) -> Result<i64, &'static str> {
    let (column_passes, unroll) = match ic {
        4 => (7, 1),
        8 => (4, 2),
        16 => (2, 4),
        32 | 64 => (1, 8),
        _ => return Err("array width"),
    };
    if batch != 1 {
        return Err("batch");
    }
    if features % 32 != 0 {
        return Err("output channels");
    }
    let cycles = if kernel == 7 {
        if h % 16 != 0 || w % 16 != 0 {
            return Err("output size");
        }
        // On larger arrays two extra cycles pop each window-buffer row.
        let row = if ic >= 16 { 18 } else { 16 };
        (w / 16) * (h / 16) * 7 * column_passes * 16 * row
    } else {
        h * 16 * (16 / unroll) * w
    };
    // Column expansion first shortens K1, then K0. Keep the same
    // refusal when either loop cannot spread its features any further.
    let mut outer = features / 32;
    let mut inner = 2;
    if oc < 16 {
        outer *= 16 / oc;
    } else {
        let mut shrink = oc / 16;
        for n in [&mut outer, &mut inner] {
            while *n > 1 && *n % 2 == 0 && shrink > 1 {
                *n /= 2;
                shrink /= 2;
            }
        }
        if shrink > 1 {
            return Err("array height");
        }
    }
    Ok(cycles * outer * inner)
}

use crate::hardware::Hardware;
use crate::plan::Engine;
use crate::program::{Arg, Cut, Op, OpKind, Pass, Program, Value, ValueId};

pub fn dims(s: &[i64]) -> String {
    s.iter().map(i64::to_string).collect::<Vec<_>>().join("x")
}
fn tiling(pass: &Pass) -> String {
    let Some(cut) = &pass.cut else {
        return String::new();
    };
    let mut s = format!("slots {}", pass.slots);
    match cut {
        Cut::Grid { tile, grid } => s += &format!("; tile {} grid {}", dims(tile), dims(grid)),
        Cut::Mapped { orders, blocks } => {
            let names = ["FX", "FY", "OX", "OY", "OC", "IC", "ON"];
            for l in 1..=2 {
                s += &format!("; L{l}");
                let loops = names.iter().zip(orders.iter().zip(blocks));
                let mut loops: Vec<_> = loops.filter(|(_, (_, block))| block[l] > 1).collect();
                loops.sort_by_key(|(_, (order, _))| order[l]);
                for (name, (_, block)) in loops {
                    s += &format!(" {name}{}", block[l]);
                }
            }
        }
    }
    s
}
/// A dtype as PyTorch prints it: its own ones with their module.
fn dtype(value: &Value) -> String {
    let name = value.stored_as.name();
    if value.stored_as == value.computed_as {
        format!("torch.{name}")
    } else {
        name.into()
    }
}
/// The dtypes of these values, of several as Python prints them together.
fn dtypes(program: &Program, values: &[ValueId]) -> String {
    if let [value] = values {
        return dtype(&program.values[*value]);
    }
    let names = values.iter().map(|&v| {
        let value = &program.values[v];
        match value.stored_as == value.computed_as {
            true => "None".into(),
            false => format!("'{}'", value.stored_as.name()),
        }
    });
    format!("({})", names.collect::<Vec<String>>().join(", "))
}

/// The shape of the value with the most elements.
fn largest<'a>(program: &'a Program, values: &[ValueId]) -> &'a [i64] {
    let shapes = values.iter().map(|&v| program.shape(v));
    let largest = shapes.max_by_key(|shape| shape.iter().product::<i64>());
    largest.unwrap_or_default()
}

pub struct Detail {
    pub slot: usize,
    pub kind: &'static str,
    pub units: String,
    pub input: String,
    pub weight: String,
    pub output: String,
    pub dtypes: String,
    pub tiling: String,
    pub work: i64,
    pub ideal: i64,
    pub analytic: i64,
    pub measured: Option<i64>,
    pub calibration: &'static str,
}
impl Detail {
    pub fn new(program: &Program, pass: &Pass, hw: &Hardware) -> Result<Self, String> {
        let price = &pass.price;
        let a = anchor(program, pass).ok_or("a dispatch without an op")?;
        let body = &program.bodies[pass.body];
        let results: Vec<_> = body.results.iter().filter_map(Arg::id).collect();
        let mut operands = a.operands();
        let first: Vec<_> = operands.next().into_iter().collect();
        let (read, made) = match results[..] {
            // Python reports such a pass by the pick of its last result.
            [.., last] if results.len() > 1 && !pass.scratch.is_empty() && !a.kind.is_product() => {
                (results, vec![last])
            }
            _ => (first, a.results.clone()),
        };
        let out = largest(program, &made);
        let output = dims(out);
        let count: i64 = out.iter().product();
        let input = largest(program, &read);
        let size = input.iter().product();
        let mut types = dtypes(program, &read);
        let mut weight = String::new();
        let [ic, oc] = hw.array;
        let peak = |work: i64, lanes: i64| (work as u64).div_ceil(lanes.max(1) as u64) as i64;
        let (kind, work, ideal) = if a.kind.is_product() {
            let w = operands
                .next()
                .ok_or_else(|| format!("{} has no weight", a.name))?;
            types += &format!(",{}", dtype(&program.values[w]));
            let wd = program.shape(w);
            weight = dims(wd);
            if matches!(a.kind, OpKind::Conv(_)) && wd.len() == 4 && out.len() == 4 {
                let nhwc = matches!(a.args.get("layout"), Arg::Text(layout) if layout == "nhwc");
                let groups = a.args.get("groups").int().unwrap_or(1);
                let (c, kh, kw) = if nhwc && groups == 1 {
                    (wd[2], wd[0], wd[1])
                } else {
                    (wd[1], wd[2], wd[3])
                };
                let (h, w, f) = if nhwc {
                    (out[1], out[2], out[3])
                } else {
                    (out[2], out[3], out[1])
                };
                let work = count * c * kh * kw;
                let stem = c == 3 && groups == 1 && kh == kw && matches!(kh, 7 | 16);
                let ideal = if stem {
                    replicated(ic, oc, kh, out[0], h, w, f)
                        .map_err(|e| format!("{}: unsupported image stem {e}", a.name))?
                } else {
                    peak(work, oc * ic.min(c))
                };
                ("conv", work, ideal)
            } else {
                let k = input.last().copied().unwrap_or(1);
                let vector = if wd.len() > 2 && input.len() > 1 {
                    input[input.len() - 2] == 1
                } else {
                    size == k
                };
                let lanes = match (vector, price.engine) {
                    (false, _) => ic * oc,
                    (true, Engine::MatrixVector) => hw.matrix_vector_lanes,
                    (true, _) => hw.lanes,
                };
                ("gemm", count * k, peak(count * k, lanes))
            }
        } else {
            // A pool fetches one lane group per tap per output group. A
            // reduction reads its full input.
            let kernel = a.args.get("kernel_size");
            let work = match kernel.items() {
                _ if !a.target.contains("pool") => count.max(size),
                [h, w] => count * h.int().unwrap_or(1) * w.int().unwrap_or(1),
                _ => count * kernel.int().map_or_else(|| size / count, |k| k * k),
            };
            ("vector", work, peak(work, hw.lanes))
        };
        let mut lanes = vec![];
        if price.engine != Engine::None {
            lanes.push(price.engine.name())
        }
        if price.spmm {
            lanes.push("spmm")
        }
        if price.vector {
            lanes.push("vector")
        }
        Ok(Self {
            slot: 0,
            kind,
            units: lanes.join("/"),
            input: dims(input),
            weight,
            output,
            dtypes: format!("{types}->{}", dtypes(program, &made)),
            tiling: tiling(pass),
            work,
            ideal,
            analytic: price.span,
            measured: None,
            calibration: "",
        })
    }
}

/// The op a dispatch is reported as: its product, or else the first op that is
/// more than the decoding of an operand, though it may only rename one. One
/// with scratch memory for a single op is reported as its last.
fn anchor<'a>(program: &'a Program, pass: &Pass) -> Option<&'a Op> {
    let ops = || {
        program.bodies[pass.body]
            .order
            .iter()
            .map(|&op| &program[op])
    };
    let one = program.prims(pass.body).count() == 1;
    let whole = || {
        ops()
            .next_back()
            .filter(|_| one && !pass.scratch.is_empty())
    };
    ops()
        .find(|op| op.kind.is_product())
        .or_else(whole)
        .or_else(|| ops().find(|op| op.symbol() != "dequantize"))
        .or_else(|| ops().next_back())
}
