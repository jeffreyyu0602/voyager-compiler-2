//! The numbers of a program's control flow. Loop variables, counters and indices
//! stay integral. Floating-point data is carried through branches and loops
//! without reinterpreting values as indices.
use crate::program::Arithmetic;
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug)]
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

/// The quotient and the remainder as Python has them, the remainder with the
/// sign of the divisor.
fn divmod(a: i64, b: i64) -> Option<(i64, i64)> {
    let (q, r) = (a.checked_div(b)?, a.checked_rem(b)?);
    let adjust = r != 0 && (r < 0) != (b < 0);
    Some(if adjust { (q - 1, r + b) } else { (q, r) })
}

impl Arithmetic {
    /// What the operator gives for these operands; `Select` reads three of them
    /// and every other one two.
    pub fn of(self, operands: [Scalar; 3]) -> Result<Scalar, ()> {
        use Ordering::{Equal, Greater, Less};
        let [x, y, z] = operands;
        let order = x.compare(y);
        let holds = |yes: bool| Ok(Int(i64::from(yes)));
        let whole = |ints: fn(i64, i64) -> Option<i64>, floats: fn(f64, f64) -> f64| match (x, y) {
            (Int(a), Int(b)) => ints(a, b).map(Int).ok_or(()),
            _ => Ok(Float(floats(x.float(), y.float()))),
        };
        match self {
            Self::Equal => holds(order == Some(Equal)),
            Self::NotEqual => holds(order != Some(Equal)),
            Self::Less => holds(order == Some(Less)),
            Self::LessOrEqual => holds(matches!(order, Some(Less | Equal))),
            Self::Greater => holds(order == Some(Greater)),
            Self::GreaterOrEqual => holds(matches!(order, Some(Greater | Equal))),
            Self::Select => Ok(if x.truth() { y } else { z }),
            Self::Add => whole(i64::checked_add, |a, b| a + b),
            Self::Sub => whole(i64::checked_sub, |a, b| a - b),
            Self::Mul => whole(i64::checked_mul, |a, b| a * b),
            Self::FloorDiv | Self::Mod if !y.truth() => Err(()),
            Self::FloorDiv => whole(|a, b| Some(divmod(a, b)?.0), |a, b| float_divmod(a, b).0),
            Self::Mod => whole(|a, b| Some(divmod(a, b)?.1), |a, b| float_divmod(a, b).1),
            Self::And => Ok(Int(x.integer()? & y.integer()?)),
            Self::Or => Ok(Int(x.integer()? | y.integer()?)),
        }
    }
}

/// The index of one loop in a step number, `inner` steps of the loops in it to
/// each of its own `length`.
pub fn digit(step: i64, inner: i64, length: i64) -> i64 {
    step.div_euclid(inner).rem_euclid(length)
}

pub type Slot = usize;
#[derive(Clone)]
pub enum Expr {
    /// An operator of two operands names the second one twice.
    Of(Arithmetic, [Slot; 3]),
    Least(Slot, Slot),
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
            Expr::Of(operator, operands) => operator
                .of(operands.map(|slot| v[slot]))
                .map_err(|_| invalid())?,
            Expr::Least(a, b) if v[a].compare(v[b]) == Some(Ordering::Greater) => v[b],
            Expr::Least(a, _) => v[a],
            Expr::Digit(step, inner, length) => {
                let step = v[step].integer().map_err(|_| invalid())?;
                Int(digit(step, inner, length))
            }
            Expr::Clip(s, pad, block, bound) => {
                let x = v[s].integer().map_err(|_| invalid())? - pad;
                Int((x + block).clamp(0, bound) - x.clamp(0, bound))
            }
        };
        Ok(())
    }
}
