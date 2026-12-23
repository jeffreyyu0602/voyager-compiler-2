//! Scalar operations for FX and protobuf control flow. Loop variables,
//! counters and indices stay integral. Floating-point data is carried
//! through branches and loops without reinterpreting values as indices.

use std::cmp::Ordering;

#[derive(Clone, Copy)]
pub enum Scalar {
    Int(i64),
    Float(f64),
}
use Scalar::{Float, Int};

impl Scalar {
    pub fn integer(self) -> Result<i64, ()> {
        match self {
            Int(n) => Ok(n),
            Float(_) => Err(()),
        }
    }
    fn float(self) -> f64 {
        match self {
            Int(n) => n as f64,
            Float(x) => x,
        }
    }
    pub fn truth(self) -> bool {
        match self {
            Int(n) => n != 0,
            Float(x) => x != 0.0,
        }
    }

    // Mixed comparisons must not lose low bits of an index above 2^53.
    fn compare(self, other: Scalar) -> Option<Ordering> {
        match (self, other) {
            (Int(a), Int(b)) => Some(a.cmp(&b)),
            (Float(a), Float(b)) => a.partial_cmp(&b),
            (Int(a), Float(b)) => {
                if b.is_nan() {
                    return None;
                }
                let cmp = (a as i128).cmp(&(b as i128));
                if cmp == Ordering::Equal {
                    0.0f64.partial_cmp(&b.fract())
                } else {
                    Some(cmp)
                }
            }
            (Float(_), Int(_)) => other.compare(self).map(Ordering::reverse),
        }
    }
}

// Python's floating // and % adjust the sign of fmod, then round the
// quotient of the remainder-free operands to its nearest integral value.
fn float_divmod(a: f64, b: f64) -> (f64, f64) {
    let mut r = a % b;
    let mut q = (a - r) / b;
    if r == 0.0 {
        r = 0.0f64.copysign(b);
    } else if r.is_sign_negative() != b.is_sign_negative() {
        r += b;
        q -= 1.0;
    }
    let whole = if q == 0.0 {
        0.0f64.copysign(a / b)
    } else if q - q.floor() > 0.5 {
        q.floor() + 1.0
    } else {
        q.floor()
    };
    (whole, r)
}

// Round an integer ratio once, even when an operand is wider than the
// significand of f64. The scaled numerator needs at most 117 bits here.
fn ratio(x: i64, y: i64) -> f64 {
    const PRECISION: i32 = f64::MANTISSA_DIGITS as i32 - 1;
    let a = x.unsigned_abs() as u128;
    let b = y.unsigned_abs() as u128;
    if a <= 1 << PRECISION && b <= 1 << PRECISION || a == 0 {
        return x as f64 / y as f64;
    }
    let mut exponent = a.ilog2() as i32 - b.ilog2() as i32;
    if (a << (-exponent).max(0)) < (b << exponent.max(0)) {
        exponent -= 1;
    }
    let shift = PRECISION - exponent;
    let n = a << shift.max(0);
    let d = b << (-shift).max(0);
    let mut significand = n / d;
    let two_r = 2 * (n % d);
    if two_r > d || (two_r == d && significand % 2 == 1) {
        significand += 1;
    }
    let rounded = significand as f64 * 2.0f64.powi(-shift);
    if (x < 0) != (y < 0) {
        -rounded
    } else {
        rounded
    }
}

// Numeric codes follow protobuf.OPERATORS and protobuf.UNARY.
fn binary(op: i64, x: Scalar, y: Scalar) -> Result<Scalar, ()> {
    if matches!(op, 3 | 4 | 30) && !y.truth() {
        return Err(());
    }
    match op {
        5..=10 => {
            use Ordering::{Equal, Greater, Less};
            let order = x.compare(y);
            let success = match op {
                5 => order == Some(Equal),
                6 => order != Some(Equal),
                7 => order == Some(Less),
                8 => matches!(order, Some(Less | Equal)),
                9 => order == Some(Greater),
                _ => matches!(order, Some(Greater | Equal)),
            };
            return Ok(Int(i64::from(success)));
        }
        14 | 15 => {
            let swap = if op == 14 {
                Ordering::Greater
            } else {
                Ordering::Less
            };
            return Ok(if x.compare(y) == Some(swap) { y } else { x });
        }
        30 => {
            return Ok(Float(match (x, y) {
                (Int(a), Int(b)) => ratio(a, b),
                _ => x.float() / y.float(),
            }))
        }
        _ => {}
    }
    if let (Int(a), Int(b)) = (x, y) {
        let n = match op {
            0 => a.checked_add(b).ok_or(())?,
            1 => a.checked_sub(b).ok_or(())?,
            2 => a.checked_mul(b).ok_or(())?,
            3 | 4 => {
                let r = a.checked_rem(b).ok_or(())?;
                let adjust = r != 0 && (r < 0) != (b < 0);
                if op == 3 {
                    a / b - i64::from(adjust)
                } else if adjust {
                    r + b
                } else {
                    r
                }
            }
            11 => a & b,
            12 => a | b,
            13 => a ^ b,
            31 if b >= 0 && a == 0 => 0,
            31 if (0..64).contains(&b) => {
                let n = a << b;
                if n >> b != a {
                    return Err(());
                }
                n
            }
            32 if b >= 0 => a >> b.min(63),
            33 if b >= 0 => a.checked_pow(u32::try_from(b).map_err(|_| ())?).ok_or(())?,
            33 if a != 0 => return Ok(Float((a as f64).powf(b as f64))),
            _ => return Err(()),
        };
        return Ok(Int(n));
    }
    let (a, b) = (x.float(), y.float());
    Ok(Float(match op {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => float_divmod(a, b).0,
        4 => float_divmod(a, b).1,
        33 if !(a == 0.0 && b < 0.0) => a.powf(b),
        _ => return Err(()),
    }))
}

fn unary(op: i64, value: Scalar) -> Result<Scalar, ()> {
    Ok(match (op, value) {
        (34, Int(n)) => Int(n.checked_neg().ok_or(())?),
        (34, Float(x)) => Float(-x),
        (35, Int(n)) => Int(n.checked_abs().ok_or(())?),
        (35, Float(x)) => Float(x.abs()),
        (37, _) => Float(value.float()),
        (40, _) => Int(i64::from(value.truth())),
        (36 | 38 | 39 | 41, Int(n)) => Int(n),
        (36 | 38 | 39 | 41, Float(x)) if x.is_finite() => {
            let n = match op {
                36 => x.trunc(),
                38 => x.ceil(),
                39 => x.floor(),
                _ => x.round_ties_even(),
            };
            Int(i64::try_from(n as i128).map_err(|_| ())?)
        }
        _ => return Err(()),
    })
}

pub type Slot = usize;
#[derive(Clone)]
pub enum Expr {
    Unary(i64, Slot),
    Binary(i64, Slot, Slot),
    Select(Slot, Slot, Slot),
    Digit(Slot, i64, i64),
    Clip(Slot, i64, i64, i64),
}
#[derive(Clone)]
pub struct Calc {
    pub dst: Slot,
    pub input: Expr,
}
impl Calc {
    pub fn run(&self, v: &mut [Scalar]) -> Result<(), String> {
        let invalid = || format!("invalid scalar operation at slot {}", self.dst);
        v[self.dst] = match self.input {
            Expr::Unary(op, a) => unary(op, v[a]).map_err(|_| invalid())?,
            Expr::Binary(op, a, b) => binary(op, v[a], v[b]).map_err(|_| invalid())?,
            Expr::Select(p, t, f) => v[if v[p].truth() { t } else { f }],
            Expr::Digit(s, stride, dim) => Int(v[s]
                .integer()
                .map_err(|_| invalid())?
                .div_euclid(stride)
                .rem_euclid(dim)),
            Expr::Clip(s, pad, block, bound) => {
                let x = v[s].integer().map_err(|_| invalid())? - pad;
                Int((x + block).clamp(0, bound) - x.clamp(0, bound))
            }
        };
        Ok(())
    }
}
pub fn operator(name: &str, a: &[Slot]) -> Result<Expr, String> {
    use Expr::*;
    let name = match name {
        "min" => "sym_min",
        "max" => "sym_max",
        "__and__" => "and_",
        "__or__" => "or_",
        x => x,
    };
    let op = match name {
        "add" => 0,
        "sub" => 1,
        "mul" => 2,
        "floordiv" => 3,
        "mod" => 4,
        "eq" => 5,
        "ne" => 6,
        "lt" => 7,
        "le" => 8,
        "gt" => 9,
        "ge" => 10,
        "and_" => 11,
        "or_" => 12,
        "xor" => 13,
        "sym_min" => 14,
        "sym_max" => 15,
        "truediv" => 30,
        "lshift" => 31,
        "rshift" => 32,
        "pow" => 33,
        "neg" => 34,
        "abs" => 35,
        "sym_int" => 36,
        "sym_float" => 37,
        "ceil" => 38,
        "floor" => 39,
        "truth" => 40,
        "round" => 41,
        _ => return Err(format!("unsupported scalar operator {name}")),
    };
    match *a {
        [x] if op >= 34 => Ok(Unary(op, x)),
        [x, y] if op < 34 => Ok(Binary(op, x, y)),
        _ => Err(format!("invalid arguments to {name}")),
    }
}
