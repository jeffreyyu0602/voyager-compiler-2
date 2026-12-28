//! What an op makes of several elements: the dims a reduction folds, and the
//! windows of convs and pools.
use super::matrix::{place, Matrix};
use super::module::{fail, Module, OpId, Result, ValueId};
use super::ops::{self, Target};
use super::views::places;

/// A window over rows and columns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Taps {
    pub size: [i64; 2],
    pub stride: [i64; 2],
    pub padding: [i64; 2],
    pub dilation: [i64; 2],
}

impl Taps {
    /// Whether every window has a part of its own of an image of so many rows and columns,
    /// and these parts, as long as the stride, are the whole image.
    pub fn cuts_evenly(&self, image: [i64; 2]) -> bool {
        let sides = image.iter().zip(self.stride);
        let mut sides = sides.zip(self.size.iter().zip(self.dilation));
        let mut fits = |((length, stride), (size, dilation)): ((&i64, i64), (&i64, i64))| {
            (size - 1) * dilation < stride && length % stride == 0
        };
        self.padding == [0; 2] && sides.all(&mut fits)
    }
}

/// A reduction: how it joins two elements, and along which dims.
#[derive(Clone, Debug, PartialEq)]
pub struct Fold {
    pub how: Join,
    pub dims: Vec<usize>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Join {
    Sum,
    Mean,
    Max,
    Min,
}

/// A 2-D pool: how it joins the elements of a window, and the order in which the last dims of
/// its image and its result lie, by the letters that `MatrixOp` has.
pub struct Pool {
    pub op: &'static str,
    pub how: Join,
    pub order: &'static str,
}

const fn plain(op: &'static str, how: Join) -> Pool {
    let order = "khw";
    Pool { op, how, order }
}

/// PyTorch's own.
const PLAIN: [Pool; 4] = [
    plain("aten.max_pool2d", Join::Max),
    plain("aten.avg_pool2d", Join::Mean),
    plain("aten.adaptive_avg_pool2d", Join::Mean),
    plain("aten._adaptive_avg_pool2d", Join::Mean),
];

/// PyTorch's, and those of the backends.
pub fn pools() -> impl Iterator<Item = &'static Pool> {
    let own = crate::DIALECTS.iter().flat_map(|own| own.pools);
    PLAIN.iter().chain(own)
}

impl Target {
    pub fn is_pool(self) -> bool {
        self.schema().pool.is_some()
    }
}

/// Which dims of a value of so many the rows and the columns of an image are.
pub fn sides(order: &str, rank: usize) -> Result<[usize; 2]> {
    match (place(order, 'h', rank), place(order, 'w', rank)) {
        (Some(rows), Some(columns)) => Ok([rows, columns]),
        _ => fail("an image has rows and columns"),
    }
}

impl Module {
    /// How `op` reduces; None for any other op.
    pub fn fold_of(&self, op: OpId) -> Result<Option<Fold>> {
        let op = &self[op];
        let how = match op.target {
            ops::SUM => Join::Sum,
            ops::MEAN => Join::Mean,
            // Of conditions, whether any holds.
            ops::AMAX | ops::ANY => Join::Max,
            ops::AMIN => Join::Min,
            _ => return Ok(None),
        };
        let rank = self.shape(op.arg("self")?).len();
        let dims: Option<Vec<i64>> = match op.target {
            ops::AMAX | ops::AMIN => Some(op.arg("dim")?),
            ops::ANY => Some(vec![op.arg("dim")?]),
            _ => op.arg("dim")?,
        };
        let dims = dims.filter(|dims| !dims.is_empty());
        let dims = dims.unwrap_or_else(|| (0..rank as i64).collect());
        let mut dims = places(dims, rank)?;
        dims.sort_unstable();
        Ok(Some(Fold { how, dims }))
    }

    /// The sum over the last dim that alone reads what `op` multiplies, as in a GEMM that is
    /// written so. Its products are many times larger than what goes in and what comes out.
    pub fn summed_by(&self, op: OpId) -> Result<Option<OpId>> {
        let operation = &self[op];
        let (ops::MUL, &[result]) = (operation.target, &operation.results[..]) else {
            return Ok(None);
        };
        let &[reader] = &self[result].users[..] else {
            return Ok(None);
        };
        let last = self.shape(result).len().checked_sub(1);
        let fold = self.fold_of(reader)?;
        let adds_up = |fold: &Fold| fold.how == Join::Sum && last == fold.dims.first().copied();
        Ok(fold.filter(adds_up).map(|_| reader))
    }

    /// The order of the image that a 2-D conv or pool reads, and that of what it gives; None
    /// for any other op.
    pub fn image_orders(&self, op: OpId) -> Result<Option<[String; 2]>> {
        if let Some(pool) = self[op].target.schema().pool {
            return Ok(Some([pool.order.to_string(), pool.order.to_string()]));
        }
        let orders = self.matrix(op)?.map(|matrix| matrix.orders);
        let of_conv = orders.filter(|[image, ..]| image.contains('h'));
        Ok(of_conv.map(|[image, _, result]| [image, result]))
    }

    /// The sizes of the rows and columns.
    fn side_lengths(&self, value: ValueId, order: &str) -> Result<[i64; 2]> {
        let shape = self.shape(value);
        Ok(sides(order, shape.len())?.map(|dim| shape[dim]))
    }

    /// The rows and columns of the image that a 2-D conv or pool reads, and of the one that
    /// it gives.
    pub fn images(&self, op: OpId) -> Result<[[i64; 2]; 2]> {
        let Some([read, given]) = self.image_orders(op)? else {
            return fail("it reads no image");
        };
        let image = match self.matrix(op)? {
            Some(matrix) => matrix.input,
            None => self[op].all_input_values()[0],
        };
        Ok([
            self.side_lengths(image, &read)?,
            self.side_lengths(self[op].results[0], &given)?,
        ])
    }

    /// The window of a 2-D conv or pool; None for any other op. That of an
    /// adaptive pool follows from its result: an error if the windows differ.
    pub fn taps(&self, op: OpId) -> Result<Option<Taps>> {
        if self.image_orders(op)?.is_none() {
            return Ok(None);
        }
        let matrix = self.matrix(op)?;
        let operation = &self[op];
        let has = |name: &str| operation.target.schema().position(name).is_some();
        // One number stands for both, none for `default`.
        let pair = |name: &str, default: [i64; 2]| {
            if !has(name) {
                return Ok(default);
            }
            match operation.arg::<Vec<i64>>(name)?[..] {
                [] => Ok(default),
                [both] => Ok([both; 2]),
                [rows, columns] => Ok([rows, columns]),
                _ => fail(format!("{name} has a number for rows and columns")),
            }
        };
        let (size, stride) = match matrix {
            Some(Matrix { weight, orders, .. }) => (self.side_lengths(weight, &orders[1])?, [1; 2]),
            None if has("kernel_size") => {
                let size = pair("kernel_size", [1; 2])?;
                (size, size)
            }
            None => {
                let [from, to] = self.images(op)?;
                if from[0] % to[0] != 0 || from[1] % to[1] != 0 {
                    return fail("the windows of an adaptive pool differ in size");
                }
                let size = [from[0] / to[0], from[1] / to[1]];
                (size, size)
            }
        };
        Ok(Some(Taps {
            size,
            stride: pair("stride", stride)?,
            padding: pair("padding", [0; 2])?,
            dilation: pair("dilation", [1; 2])?,
        }))
    }
}
