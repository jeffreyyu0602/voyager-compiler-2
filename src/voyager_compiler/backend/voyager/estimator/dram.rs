//! DMA views are resolved once. Both synchronization and DRAMSim3
//! operate on the contiguous runs of the selected tile.
use super::*;
use libloading::Library;
use std::{
    ffi::{c_char, c_void, CString},
    path::Path,
};
use tempfile::TempDir;

fn strides(shape: &[i64]) -> Vec<i64> {
    let mut s = vec![1; shape.len()];
    for i in (1..s.len()).rev() {
        s[i - 1] = s[i] * shape[i]
    }
    s
}
#[derive(Default)]
pub struct View {
    offsets: Vec<(Slot, i64)>,
    strides: Vec<i64>,
}
impl Link<'_> {
    pub(super) fn view(&mut self, id: Id) -> Result<View, String> {
        let i = self.g.origin(id);
        let n = &self.g.nodes[i];
        let Some(source) = self.g.alias(i) else {
            return Ok(View {
                offsets: vec![],
                strides: strides(n.dims()),
            });
        };
        let mut v = self.view(source)?;
        if n.target == "voyager::subview" {
            let mut out = Vec::new();
            for (j, &stride) in v.strides.iter().enumerate() {
                let offset = self.value(&self.g.scalar(&n.arg(1).items()[j])?)?;
                v.offsets.push((offset, stride));
                if !n.arg(4).items().iter().any(|s| s.int() == Some(j as i64)) {
                    out.push(stride * n.arg(3).items()[j].int().ok_or("nonconstant view stride")?);
                }
            }
            v.strides = out;
        } else if self.g.nodes[source].dims() != n.dims() {
            let src = self.g.nodes[source].dims();
            let large = |s: &&i64| **s != 1;
            if src.iter().filter(large).eq(n.dims().iter().filter(large)) {
                let mut seq = v
                    .strides
                    .iter()
                    .zip(src)
                    .filter_map(|(&s, &d)| (d != 1).then_some(s));
                v.strides = n
                    .dims()
                    .iter()
                    .map(|&d| if d == 1 { 0 } else { seq.next().unwrap() })
                    .collect()
            } else {
                if src
                    .iter()
                    .zip(&v.strides)
                    .zip(strides(src))
                    .any(|((&d, &s), r)| d != 1 && r != s)
                {
                    return Err(format!("{} reshapes a non-contiguous DRAM view", n.name));
                }
                v.strides = strides(n.dims())
            }
        }
        Ok(v)
    }
}
#[derive(Clone, Hash, PartialEq, Eq)]
pub struct BlockRuns {
    first: i64,
    len: i64,
    outer: Vec<(i64, i64)>,
}
impl Transfer {
    pub fn runs(&self, values: &[Scalar]) -> Result<BlockRuns, String> {
        let int = |s: Slot| {
            values[s]
                .integer()
                .map_err(|_| "noninteger DMA index".to_string())
        };
        if self.post.is_none() {
            return Ok(BlockRuns {
                first: 0,
                len: self.bytes(values)?,
                outer: vec![],
            });
        }
        let mut first = 0;
        for &(s, stride) in &self.view.offsets {
            first += int(s)? * stride;
        }
        let mut outer = Vec::new();
        for (d, &s) in self.sizes.iter().enumerate() {
            let stride = self.view.strides.get(d).ok_or("DMA stride rank mismatch")?;
            let size = int(s)?;
            let off = self
                .offsets
                .get(d)
                .map(|&k| int(k))
                .transpose()?
                .unwrap_or(0);
            first += (off - self.pads.get(d).copied().unwrap_or(0)).max(0) * stride;
            if size != 1 {
                outer.push((size, *stride))
            }
        }
        let mut len = 1;
        while let Some(&(n, s)) = outer.last() {
            if s != len {
                break;
            }
            len *= n;
            outer.pop();
        }
        Ok(BlockRuns { first, len, outer })
    }
}
impl BlockRuns {
    pub fn each(&self, mut f: impl FnMut(i64, i64)) {
        let count = self.outer.iter().map(|&(n, _)| n).product::<i64>();
        for mut i in 0..count {
            let mut start = self.first;
            for &(n, s) in self.outer.iter().rev() {
                start += (i % n) * s;
                i /= n;
            }
            if self.len > 0 {
                f(start, start + self.len)
            }
        }
    }
}

type Open = unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void;
type Close = unsafe extern "C" fn(*mut c_void);
type Config = unsafe extern "C" fn(*mut c_void, *mut f64);
type Counters = unsafe extern "C" fn(*mut c_void, *mut u64);
type Run = unsafe extern "C" fn(*mut c_void, *const u64, u64, i32) -> u64;
/// What DRAMSim3 charges one copy: accelerator cycles, and energy in pJ.
#[derive(Clone, Copy)]
pub struct Price {
    pub cycles: i64,
    pub energy: f64,
    pub standby: f64,
    pub requests: i64,
    pub hits: i64,
}
pub struct Dram {
    pub path: String,
    lib: Library,
    dir: TempDir,
    // vds_config order in dram/shim.cc.
    config: [f64; 16],
    cache: HashMap<(BlockRuns, bool, i64, Option<u64>), Price>,
}
fn cstr(path: &Path) -> Result<CString, String> {
    CString::new(path.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())
}
impl Dram {
    pub fn new(path: &str, lib: &Path) -> Result<Self, String> {
        let p = std::path::absolute(path).map_err(|e| e.to_string())?;
        let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mut found = false;
        let ini = text
            .lines()
            .map(|line| {
                if line
                    .split_once('=')
                    .is_some_and(|(k, _)| k.trim() == "tREFI")
                {
                    found = true;
                    "tREFI = 2147483647"
                } else {
                    line
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        if !found {
            return Err(format!("{path} does not set tREFI"));
        }
        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        std::fs::write(dir.path().join("no_refresh.ini"), ini).map_err(|e| e.to_string())?;
        let mut config = [0.; 16];
        // Safety: the bundled shim exports these C signatures. Both strings
        // live until open returns. Close every handle before unloading it.
        let lib = unsafe { Library::new(lib) }
            .map_err(|e| format!("{e}. Run src/voyager_compiler/dram/build.sh"))?;
        unsafe {
            let open = lib.get::<Open>(b"vds_open").map_err(|e| e.to_string())?;
            let close = lib.get::<Close>(b"vds_close").map_err(|e| e.to_string())?;
            let read = lib
                .get::<Config>(b"vds_config")
                .map_err(|e| e.to_string())?;
            let handle = open(cstr(&p)?.as_ptr(), cstr(dir.path())?.as_ptr());
            read(handle, config.as_mut_ptr());
            close(handle);
        }
        Ok(Self {
            path: p.display().to_string(),
            lib,
            dir,
            config,
            cache: HashMap::new(),
        })
    }
    pub fn peak(&self) -> f64 {
        let c = &self.config;
        c[3] * c[2] / (c[7] * c[1])
    }
    pub fn idle(&self, ns: f64) -> f64 {
        let c = &self.config;
        c[3] * c[4] * ns / c[1] * c[14] * c[1]
    }
    pub fn refresh(&self, ns: f64) -> f64 {
        let c = &self.config;
        ns / (c[5] * c[1]) * (c[3] * c[4]) * c[11] * c[1]
    }
    pub fn price(
        &mut self,
        g: &Graph,
        t: &Transfer,
        v: &[Scalar],
        freq: f64,
    ) -> Result<Price, String> {
        let root = t.root;
        let address = match g.memory[root] {
            Some(m) => m.start,
            None if g.nodes[root].elements() == 1 => 0,
            None => return Err(format!("{} has no DRAM address", g.nodes[root].name)),
        };
        let mut runs = t.runs(v)?;
        let bits = t.bits;
        let period = 8 * self.config[0] as i64;
        runs.first = runs.first * bits + 8 * address;
        if period > 0 {
            runs.first = runs.first.rem_euclid(period);
        }
        runs.len *= bits;
        for (_, s) in &mut runs.outer {
            *s *= bits
        }
        let key = (runs, !t.read, bits, t.fill.map(f64::to_bits));
        if let Some(&p) = self.cache.get(&key) {
            return Ok(p);
        }
        let c = &self.config;
        let line = c[2] as i64;
        let mut addresses = vec![];
        key.0.each(|a, b| {
            for i in a / (8 * line)..=(b - 1) / (8 * line) {
                let address = (i * line) as u64;
                if addresses.last() != Some(&address) {
                    addresses.push(address)
                }
            }
        });
        if let Some(fill) = t.fill {
            addresses.truncate((fill * addresses.len() as f64).ceil() as usize);
        }
        let mut counts = [0u64; 12];
        let n = addresses.len() as u64;
        // vds_run borrows the n aligned addresses only for this call.
        // vds_counters writes the twelve counters defined by the shim.
        let cycles = unsafe {
            let open = self
                .lib
                .get::<Open>(b"vds_open")
                .map_err(|e| e.to_string())?;
            let close = self
                .lib
                .get::<Close>(b"vds_close")
                .map_err(|e| e.to_string())?;
            let run = self.lib.get::<Run>(b"vds_run").map_err(|e| e.to_string())?;
            let read = self
                .lib
                .get::<Counters>(b"vds_counters")
                .map_err(|e| e.to_string())?;
            let handle = open(
                cstr(&self.dir.path().join("no_refresh.ini"))?.as_ptr(),
                cstr(self.dir.path())?.as_ptr(),
            );
            let cycles = run(handle, addresses.as_ptr(), n, i32::from(!t.read));
            read(handle, counts.as_mut_ptr());
            close(handle);
            cycles
        };
        if cycles == u64::MAX {
            return Err(format!("DRAMSim3 stalled after {n} requests"));
        }
        let tick = c[1];
        let ns = cycles as f64 * tick / (1. - c[6] / c[5]);
        let energy =
            (counts[1] as f64 * c[8] + counts[3] as f64 * c[9] + counts[4] as f64 * c[10]) * tick;
        let standby =
            (counts[9] as f64 * c[13] + counts[10] as f64 * c[14] + counts[11] as f64 * c[15])
                * tick
                + self.idle(ns - cycles as f64 * tick);
        let price = Price {
            cycles: (ns * freq).ceil() as i64,
            energy,
            standby,
            requests: n as i64,
            hits: (counts[5] + counts[6]) as i64,
        };
        self.cache.insert(key, price);
        Ok(price)
    }
}
