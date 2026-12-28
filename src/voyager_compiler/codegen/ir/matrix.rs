//! GEMMs and convs: which operand of one is the weight, and in which order the dims of each
//! lie.
use super::module::{Module, OpId, Result, ValueId};
use super::ops::{self, Target};

/// A matrix op. An order has a letter for each of the last dims, the outermost first: `k`
/// is summed over, `n` are the output features, `r` the rows of a GEMM; of a conv `b` is the
/// batch, `h` and `w` the rows and columns of its maps or its window. The dims ahead are
/// batch dims, as in `aten.matmul`.
pub struct MatrixOp {
    pub op: &'static str,
    /// The argument that it is, and its order.
    pub input: (&'static str, &'static str),
    pub weight: (&'static str, &'static str),
    /// With `transpose_output`, if the op has that, the last two dims are swapped.
    pub result: &'static str,
}

/// PyTorch's own.
const PLAIN: [MatrixOp; 6] = [
    MatrixOp {
        op: "aten.linear",
        input: ("input", "rk"),
        weight: ("weight", "nk"),
        result: "rn",
    },
    MatrixOp {
        op: "aten.matmul",
        input: ("self", "rk"),
        weight: ("other", "kn"),
        result: "rn",
    },
    MatrixOp {
        op: "aten.conv2d",
        input: ("input", "bkhw"),
        weight: ("weight", "nkhw"),
        result: "bnhw",
    },
    MatrixOp {
        op: "quantized_ops.linear_mx",
        input: ("input", "rk"),
        weight: ("weight", "nk"),
        result: "rn",
    },
    MatrixOp {
        op: "quantized_ops.matmul_mx",
        input: ("self", "rk"),
        weight: ("other", "kn"),
        result: "rn",
    },
    MatrixOp {
        op: "quantized_ops.conv2d_mx",
        input: ("input", "bkhw"),
        weight: ("weight", "nkhw"),
        result: "bnhw",
    },
];

/// The operands of a matrix op, and the orders of the input, the weight and the result. A
/// vector has no rows, or no features: its letter is missing.
pub struct Matrix {
    pub input: ValueId,
    pub weight: ValueId,
    pub orders: [String; 3],
}

impl Matrix {
    /// The groups of a conv, 1 for a GEMM: each takes as many channels of the image as the
    /// weight has.
    pub fn groups(&self, module: &Module) -> i64 {
        let [input, weight, _] = &self.orders;
        let [all, own] = [(self.input, input), (self.weight, weight)].map(|(value, order)| {
            let shape = module.shape(value);
            place(order, 'k', shape.len()).map_or(1, |dim| shape[dim])
        });
        all / own
    }
}

/// PyTorch's, and those of the backends.
pub fn ops() -> impl Iterator<Item = &'static MatrixOp> {
    let own = crate::DIALECTS.iter().flat_map(|own| own.matrix_ops);
    PLAIN.iter().chain(own)
}

impl Target {
    /// Whether it is a GEMM or a conv.
    pub fn is_matrix(self) -> bool {
        self.schema().matrix.is_some()
    }
}

impl Module {
    /// Whether it is a GEMM whose weight has no batch dims, as that of a linear layer.
    pub fn is_linear(&self, op: OpId) -> bool {
        let matrix = self.matrix(op).ok().flatten();
        matrix.is_some_and(|matrix| {
            let has_window = matrix.orders[1].contains('h');
            !has_window && self.shape(matrix.weight).len() == 2
        })
    }

    /// What a matrix op reads and how it lies; None for any other op.
    pub fn matrix(&self, op: OpId) -> Result<Option<Matrix>> {
        let op = &self[op];
        let Some(own) = op.target.schema().matrix else {
            return Ok(None);
        };
        let (input, weight): (ValueId, ValueId) = (op.arg(own.input.0)?, op.arg(own.weight.0)?);
        let whole = |value: ValueId, order: &str| match self.shape(value).len() < order.len() {
            true => "k".to_string(),
            false => order.to_string(),
        };
        let input_order = whole(input, own.input.1);
        let weight_order = whole(weight, own.weight.1);
        let has = |letter: &char| input_order.contains(*letter) || weight_order.contains(*letter);
        let mut result: Vec<char> = own.result.chars().filter(has).collect();
        let is_turned = op.target.schema().position(ops::TRANSPOSE_OUTPUT).is_some()
            && op.arg::<bool>(ops::TRANSPOSE_OUTPUT)?;
        if is_turned {
            let last = result.len() - 1;
            result.swap(last - 1, last);
        }
        Ok(Some(Matrix {
            input,
            weight,
            orders: [input_order, weight_order, result.into_iter().collect()],
        }))
    }

    /// Where the input and the weight of a matrix op stand among its `named_values`. Both can
    /// be the same value.
    pub fn matrix_operands(&self, op: OpId) -> Option<[usize; 2]> {
        let own = self[op].target.schema().matrix?;
        let named = self[op].named_values();
        let place = |wanted| named.iter().position(|&(name, _)| name == wanted);
        Some([place(own.input.0)?, place(own.weight.0)?])
    }
}

/// Which dim of a value of so many has a letter of its order.
pub fn place(order: &str, letter: char, rank: usize) -> Option<usize> {
    let behind = order.chars().rev().position(|own| own == letter)?;
    Some(rank - 1 - behind)
}
