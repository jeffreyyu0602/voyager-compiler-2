//! What the Operations report says of each dispatch. Dispatches run at the
//! stamped (or measured) pass price, regardless of the ideal cycles here.

// Image stems use the input controller's replication mode. The ResNet
// stem takes whole 16x16 tiles. The ViT stem holds two rows per tile.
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
        (h / 2) * 16 * (16 / unroll) * 2 * w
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

use crate::codegen::{Graph, Mapping, Node};
use crate::hardware::Hardware;
use crate::plan::{Engine, Price};
use crate::program::{Arg, ValueId};

pub fn dims(s: &[i64]) -> String {
    s.iter().map(i64::to_string).collect::<Vec<_>>().join("x")
}
fn tiling(n: &Node) -> String {
    let Some(m) = &n.mapping else {
        return String::new();
    };
    let mut s = format!("slots {}", n.slots);
    match m {
        Mapping::Vector { tile, grid } => {
            s += &format!("; tile {} grid {}", dims(tile), dims(grid))
        }
        Mapping::Matrix { order, blocks } => {
            let names = ["FX", "FY", "OX", "OY", "OC", "IC", "ON"];
            for l in 1..=2 {
                s += &format!("; L{l}");
                let mut loops: Vec<_> = (0..order.len()).filter(|&i| blocks[i][l] > 1).collect();
                loops.sort_by_key(|&i| order[i][l]);
                for i in loops {
                    s += &format!(" {}{}", names[i], blocks[i][l]);
                }
            }
        }
    }
    s
}
impl Node {
    pub(super) fn largest(&self) -> &[i64] {
        self.outputs
            .iter()
            .max_by_key(|v| v.iter().product::<i64>())
            .map_or(self.dims(), Vec::as_slice)
    }
    fn logical_dtype(&self) -> String {
        if !self.logical.is_empty() {
            return self.logical.clone();
        }
        if matches!(
            self.dtype.as_str(),
            "float32" | "bfloat16" | "float16" | "bool"
        ) {
            format!("torch.{}", self.dtype)
        } else {
            self.dtype.clone()
        }
    }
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
    pub fn new(g: &Graph, id: ValueId, hw: &Hardware, price: &Price) -> Result<Self, String> {
        let n = &g.nodes[id];
        let anchor = anchor(g, id);
        let a = &g.nodes[anchor];
        let out = a.largest();
        let output = dims(out);
        let count: i64 = out.iter().product();
        let x = a.inputs.first().map(|&j| &g.nodes[j]);
        let input = x.map_or(&[][..], Node::largest);
        let size = input.iter().product();
        let mut types = x.into_iter().map(Node::logical_dtype).collect::<Vec<_>>();
        let mut weight = String::new();
        let [ic, oc] = hw.array;
        let peak = |work: i64, lanes: i64| (work as u64).div_ceil(lanes.max(1) as u64) as i64;
        let (kind, work, ideal) = if a.product {
            let w = &g.nodes[a.inputs[1]];
            types.push(w.logical_dtype());
            let wd = w.largest();
            weight = dims(wd);
            if a.target.contains("conv") && wd.len() == 4 && out.len() == 4 {
                let nhwc = matches!(a.kw("layout"),Arg::Text(layout) if layout=="nhwc");
                let groups = a.kw("groups").int().unwrap_or(1);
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
            let kernel = a.kw("kernel_size");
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
            dtypes: format!("{}->{}", types.join(","), a.logical_dtype()),
            tiling: tiling(n),
            work,
            ideal,
            analytic: price.span,
            measured: None,
            calibration: "",
        })
    }
}

// The report identifies the original FX anchor, including view-only
// operations that do not appear among the emitted instructions.
fn anchor(g: &Graph, id: ValueId) -> ValueId {
    let n = &g.nodes[id];
    if !matches!(n.target.as_str(), "with_scratch" | "fused") {
        return id;
    }
    let mut picked = None;
    for &j in &g.regions[n.children[0]] {
        if matches!(
            g.nodes[j].target.as_str(),
            "get_attr" | "placeholder" | "output"
        ) {
            continue;
        }
        let k = anchor(g, j);
        if g.nodes[k].product {
            return k;
        }
        if n.target == "with_scratch"
            || picked.is_none_or(|i: usize| g.nodes[i].target == "quantized_ops::dequantize")
        {
            picked = Some(k)
        }
    }
    picked.unwrap_or(id)
}
