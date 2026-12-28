//! Parts of PyTorch's tensors: what a memref is while a module runs.
use super::module::{fail, Result};
use pyo3::prelude::*;
use std::ops::Range;
use std::rc::Rc;

/// A tensor of PyTorch, or a part of one.
#[derive(Clone)]
pub struct Array<'py> {
    storage: Rc<Storage<'py>>,
    /// Of its first element, counted in elements from that of the tensor.
    start: i64,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
}

struct Storage<'py> {
    tensor: Bound<'py, PyAny>,
    dtype: Bound<'py, PyAny>,
    /// Of the tensor's first element.
    address: usize,
    /// Bytes of an element.
    width: usize,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

impl<'py> Array<'py> {
    /// All of `tensor`, which must be on the CPU.
    pub fn new(tensor: Bound<'py, PyAny>) -> PyResult<Self> {
        let shape: Vec<i64> = tensor.getattr("shape")?.extract()?;
        let strides: Vec<i64> = tensor.call_method0("stride")?.extract()?;
        let storage = Storage {
            dtype: tensor.getattr("dtype")?,
            address: tensor.call_method0("data_ptr")?.extract()?,
            width: tensor.getattr("itemsize")?.extract()?,
            shape: shape.clone(),
            strides: strides.clone(),
            tensor,
        };
        Ok(Self {
            storage: Rc::new(storage),
            start: 0,
            shape,
            strides,
        })
    }

    /// As PyTorch takes it: a tensor on the same memory.
    pub fn tensor(&self) -> PyResult<Bound<'py, PyAny>> {
        let Storage {
            tensor,
            shape,
            strides,
            ..
        } = &*self.storage;
        if (self.start, &self.shape, &self.strides) == (0, shape, strides) {
            return Ok(tensor.clone());
        }
        let first: i64 = tensor.call_method0("storage_offset")?.extract()?;
        let part = (&self.shape, &self.strides, first + self.start);
        tensor.call_method1("as_strided", part)
    }

    /// The dtype PyTorch has for its elements.
    pub fn dtype(&self) -> &Bound<'py, PyAny> {
        &self.storage.dtype
    }

    /// `count` elements along `dim`, every `step`-th from `first` on.
    pub fn cut(&mut self, dim: usize, first: i64, count: i64, step: i64) -> Result<()> {
        let end = first + (count - 1).max(0) * step + count.min(1);
        if first < 0 || count < 0 || end > self.shape[dim] {
            let size = self.shape[dim];
            return fail(format!(
                "elements {first} to {end} of dim {dim}, which has {size}"
            ));
        }
        self.start += first * self.strides[dim];
        self.shape[dim] = count;
        self.strides[dim] *= step;
        Ok(())
    }

    /// The dims in another order: dim `i` is what was dim `order[i]`.
    pub fn permute(&mut self, order: &[usize]) {
        self.shape = order.iter().map(|&dim| self.shape[dim]).collect();
        self.strides = order.iter().map(|&dim| self.strides[dim]).collect();
    }

    /// Without the dims named, each of one element.
    pub fn squeeze(&mut self, dims: &[i64]) {
        let order = 0..self.shape.len();
        let order = order.filter(|&dim| !dims.contains(&(dim as i64)));
        self.permute(&order.collect::<Vec<_>>());
    }

    /// Whether it is the same elements of the same memory, in the same order.
    pub fn is_same(&self, other: &Self) -> bool {
        // By dim how many and how far apart; those that go on in each other are one.
        let steps = |array: &Self| {
            let mut all: Vec<(i64, i64)> = vec![];
            let dims = array.shape.iter().zip(&array.strides);
            for (&count, &stride) in dims.filter(|dim| *dim.0 > 1) {
                match all.last_mut() {
                    Some(outer) if outer.1 == count * stride => *outer = (outer.0 * count, stride),
                    _ => all.push((count, stride)),
                }
            }
            all
        };
        (self.address(), steps(self)) == (other.address(), steps(other))
    }

    /// Whether an element of it lies where one of another array does.
    pub fn meets(&self, other: &Self) -> bool {
        if self.storage.address != other.storage.address {
            return false;
        }
        let (own, others) = (self.stretches(), other.stretches());
        let (mut own, mut others) = (own.iter().peekable(), others.iter().peekable());
        while let (Some(one), Some(two)) = (own.peek(), others.peek()) {
            match (one.end <= two.start, two.end <= one.start) {
                (true, _) => drop(own.next()),
                (_, true) => drop(others.next()),
                _ => return true,
            }
        }
        false
    }

    /// The elements of its tensor that it has, the first ones first.
    fn stretches(&self) -> Vec<Range<i64>> {
        let mut dims: Vec<_> = self.shape.iter().zip(&self.strides).collect();
        dims.sort_by_key(|&(_, &stride)| stride);
        let mut size = 1;
        let mut starts = vec![self.start];
        for (&count, &stride) in dims {
            match stride == size {
                true => size *= count,
                false => {
                    let along = |nth| starts.iter().map(move |start| start + nth * stride);
                    starts = (0..count).flat_map(along).collect();
                }
            }
        }
        starts.sort_unstable();
        starts
            .into_iter()
            .map(|start| start..start + size)
            .collect()
    }

    /// Copies its elements to `target`, of the same shape. PyTorch converts
    /// them if that has another dtype.
    pub fn copy_to(&self, target: &Self) -> PyResult<()> {
        if self.shape != target.shape {
            let (from, to) = (&self.shape, &target.shape);
            fail(format!("{from:?} elements do not fit {to:?}"))?;
        }
        let width = self.storage.width;
        if !self.dtype().is(target.dtype()) || width > 8 {
            target.tensor()?.call_method1("copy_", (self.tensor()?,))?;
            return Ok(());
        }
        let mut runs: Vec<Run> = vec![];
        let steps = self.strides.iter().zip(&target.strides);
        for (&count, (&from, &to)) in self.shape.iter().zip(steps) {
            let [from, to] = [from, to].map(|step| step as isize * width as isize);
            let count = count as isize;
            match runs.last_mut() {
                _ if count == 1 => {}
                // Two dims without a gap between them move as one.
                Some(run) if (run.from, run.to) == (from * count, to * count) => {
                    *run = Run {
                        count: run.count * count,
                        from,
                        to,
                    }
                }
                _ => runs.push(Run { count, from, to }),
            }
        }
        // The innermost loop writes the elements that lie closest together.
        runs.sort_by_key(|run| std::cmp::Reverse(run.to));
        // Safety: `cut` keeps the elements inside the tensors, which the arrays
        // hold, and no one else writes them while Python waits for this.
        unsafe { copy_runs(self.address(), target.address(), &runs, width) };
        Ok(())
    }

    /// The number it holds, a counter's.
    pub fn number(&self) -> PyResult<i64> {
        self.tensor()?.call_method0("item")?.extract()
    }

    fn address(&self) -> *mut u8 {
        let start = self.start as usize * self.storage.width;
        (self.storage.address + start) as *mut u8
    }
}

/// A dim of a copy: how many elements it has, and the bytes from one to the
/// next where they come from and where they go.
struct Run {
    count: isize,
    from: isize,
    to: isize,
}

/// # Safety
/// All elements that the runs reach must lie in memory that can be read behind
/// `from` and written behind `to`.
unsafe fn copy_runs(from: *const u8, to: *mut u8, runs: &[Run], width: usize) {
    unsafe fn copy_run<T: Copy>(from: *const u8, to: *mut u8, run: &Run) {
        for i in 0..run.count {
            let element = from.offset(i * run.from).cast::<T>().read_unaligned();
            to.offset(i * run.to).cast::<T>().write_unaligned(element);
        }
    }
    match runs {
        [] => std::ptr::copy(from, to, width),
        [run] if (run.from, run.to) == (width as isize, width as isize) => {
            std::ptr::copy(from, to, run.count as usize * width);
        }
        [run] => match width {
            1 => copy_run::<u8>(from, to, run),
            2 => copy_run::<u16>(from, to, run),
            4 => copy_run::<u32>(from, to, run),
            _ => copy_run::<u64>(from, to, run),
        },
        [run, inner @ ..] => {
            for i in 0..run.count {
                copy_runs(
                    from.offset(i * run.from),
                    to.offset(i * run.to),
                    inner,
                    width,
                );
            }
        }
    }
}
