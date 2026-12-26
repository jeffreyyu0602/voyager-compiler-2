//! What DRAMSim3 charges a copy.
use crate::backend::voyager::copies::Runs;
use libloading::Library;
use std::{
    collections::HashMap,
    ffi::{c_char, c_void, CString},
    path::Path,
};
use tempfile::TempDir;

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
    cache: HashMap<(Runs, bool, i64, Option<u64>), Price>,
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
    /// The price of a copy of `runs` of elements of a buffer at `address`, of which
    /// the share `filled` is there.
    pub fn price(
        &mut self,
        address: i64,
        mut runs: Runs,
        bits: i64,
        is_read: bool,
        filled: Option<f64>,
        freq: f64,
    ) -> Result<Price, String> {
        let period = 8 * self.config[0] as i64;
        runs.first = runs.first * bits + 8 * address;
        if period > 0 {
            runs.first = runs.first.rem_euclid(period);
        }
        runs.length *= bits;
        for (_, s) in &mut runs.outer {
            *s *= bits
        }
        let key = (runs, !is_read, bits, filled.map(f64::to_bits));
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
        if let Some(filled) = filled {
            addresses.truncate((filled * addresses.len() as f64).ceil() as usize);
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
            let cycles = run(handle, addresses.as_ptr(), n, i32::from(!is_read));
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
