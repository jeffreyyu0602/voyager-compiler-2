//! SRAM request packing and bank switches for a strided address walk.
use crate::backend::voyager::hardware::{ceil, gcd, Hardware, BANK_SWITCH_CYCLES};
use crate::backend::voyager::program::Window as Taps;
use crate::codegen::plan::Dims;

// Requests pack within a loop only if every request ends on a row
// boundary. Misaligned pitches periodically cost a flush cycle.
pub(super) fn request(count: f64, row: i64, bound: i64, pitch: i64, port: i64) -> f64 {
    if row == 0 {
        return 0.0;
    }
    let pack = port / gcd(row, port);
    let rows = if bound > 0 && bound % pack == 0 {
        pack
    } else {
        1
    };
    let n = (count / rows as f64).ceil();
    let beat = port / 8;
    let offset = rows * pitch % beat;
    let flush = if offset == 0 {
        0.0
    } else {
        n * gcd(offset, beat) as f64 / beat as f64
    };
    n * ((rows * row) as f64 / port as f64).ceil() + flush
}

pub(super) fn walk(nest: &[(i64, i64)], width: i64, bank: i64, offset: i64) -> (i64, i64, i64) {
    let mut span = width;
    let mut linear = true;
    for &(n, stride) in nest.iter().rev() {
        if n > 1 {
            linear &= stride >= span && stride < span + bank;
            span += (n - 1) * stride;
        }
    }
    let first = offset / bank;
    let last = (offset + span - 1) / bank;
    if first == last || linear {
        return (last - first, first, last);
    }
    let (n, stride) = nest[0];
    if stride == 0 {
        let (cost, start, end) = walk(&nest[1..], width, bank, offset);
        return (n * cost + (n - 1) * i64::from(start != end), start, end);
    }
    let mut prev = first;
    let mut cost = 0;
    for i in 0..n {
        let (inner, start, end) = walk(&nest[1..], width, bank, offset + stride * i);
        cost += inner + i64::from(start != prev);
        prev = end;
    }
    (cost, first, prev)
}

// Pooling visits each output pixel, then each channel group, then the
// kernel taps. A strided channel dimension issues individual reads.
pub(super) fn pool_switches(
    sizes: &Dims,
    bits: i64,
    taps: &Taps,
    channels_last: bool,
    h: &Hardware,
) -> i64 {
    if h.bank_bytes == 0 {
        return 0;
    }
    let side = |i: usize| sizes.get(i).copied().unwrap_or(1);
    let (y, x, c) = if channels_last { (1, 2, 3) } else { (2, 3, 1) };
    let stride = |i: usize| (i + 1..sizes.len()).map(side).product::<i64>();
    let pixels = |i: usize, dim: usize| {
        let reach = taps.dilation[i] * (taps.size[i] - 1) + 1;
        (side(dim) + 2 * taps.padding[i] - reach) / taps.stride[i] + 1
    };
    let chunk = if h.accumulator_lanes > 0 {
        h.accumulator_lanes
    } else {
        h.lanes
    };
    let mut last = 0;
    let mut count = 0;
    let mut fetch = |i, n| {
        let lo = i * bits / 8;
        let start = lo / h.bank_bytes;
        let end = (lo + ceil(n * bits, 8) - 1) / h.bank_bytes;
        count += end - start + i64::from(start != last);
        last = end;
    };
    for b in 0..side(0) {
        for oy in 0..pixels(0, y) {
            for ox in 0..pixels(1, x) {
                let base = b * stride(0)
                    + oy * taps.stride[0] * stride(y)
                    + ox * taps.stride[1] * stride(x);
                for k in (0..side(c)).step_by(chunk as usize) {
                    let n = chunk.min(side(c) - k);
                    for dy in 0..taps.size[0] {
                        for dx in 0..taps.size[1] {
                            let start = base
                                + k * stride(c)
                                + dy * taps.dilation[0] * stride(y)
                                + dx * taps.dilation[1] * stride(x);
                            if stride(c) == 1 {
                                fetch(start, n)
                            } else {
                                for j in 0..n {
                                    fetch(start + j * stride(c), 1)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let beats = ceil(chunk * bits, h.vector_port());
    count * (BANK_SWITCH_CYCLES + 1 - beats).max(1)
}
