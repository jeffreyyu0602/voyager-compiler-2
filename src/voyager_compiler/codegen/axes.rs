//! Which dims of a kernel's values are the same loop.
//!
//! Every dim starts as a factor of its own. What an op says of its dims
//! ([`relate`]) makes two factors one, or splits one where a view does. What is
//! left are the *axes*: a dim is one of them, or several, the outermost first.
//!
//! Example: `sum(x.view(4, 32, 64) * y, -1)`, `x [128, 64]`: the 128 is split into
//! 4 and 32, and the kernel has the axes 4, 32 and 64.
use super::ir::folds::{sides, Fold};
use super::ir::matrix::{place as place_of, Matrix};
use super::ir::module::{fail, Module, OpId, Result};
use super::ir::ops;
use super::ir::views::Move;
use super::plan::{Dim, Loops};
use std::cmp::Reverse;
use std::collections::HashMap;

/// The entries, columns and pointers, ahead of the other results of an outlier
/// quantize.
const OUTLIER_ARRAYS: usize = 3;

/// A dim, or a part of one, while the ops are read.
pub type Factor = usize;

/// The factors of each dim of a value, the outermost first; none for a dim of
/// one element.
pub type Dims = Vec<Vec<Factor>>;

#[derive(Clone, Default)]
pub struct Factors {
    nodes: Vec<Node>,
    parts: Vec<Part>,
}

/// Neighbours of one dim that are a dim of another value: a slice of it, or a piece
/// that a cat joins.
#[derive(Clone)]
struct Part {
    own: Vec<Factor>,
    of: Vec<Factor>,
    start: i64,
}

#[derive(Clone, Copy)]
enum Node {
    Axis {
        length: i64,
        whole: bool,
    },
    Same(Factor),
    /// The outer part and the inner one.
    Split(Factor, Factor),
}

impl Factors {
    pub fn add(&mut self, length: i64) -> Factor {
        self.nodes.push(Node::Axis {
            length,
            whole: false,
        });
        self.nodes.len() - 1
    }

    pub fn dims(&mut self, shape: &[i64]) -> Dims {
        let mut dim = |&length| match length {
            1 => vec![],
            _ => vec![self.add(length)],
        };
        shape.iter().map(&mut dim).collect()
    }

    /// The axes that some factors are made of now.
    pub fn axes(&self, factors: &[Factor]) -> Vec<Factor> {
        let mut axes = Vec::with_capacity(factors.len());
        factors
            .iter()
            .for_each(|&factor| self.add_axes(factor, &mut axes));
        axes
    }
    fn add_axes(&self, factor: Factor, axes: &mut Vec<Factor>) {
        match self.nodes[factor] {
            Node::Axis { .. } => axes.push(factor),
            Node::Same(other) => self.add_axes(other, axes),
            Node::Split(outer, inner) => {
                self.add_axes(outer, axes);
                self.add_axes(inner, axes);
            }
        }
    }

    /// Has the same elements in the same order, given as factors of two values,
    /// follow the same axes. False where the factors do not nest, such as those
    /// of a view of `[6, 4]` as `[4, 6]`: then no tile cuts them.
    pub fn join(&mut self, one: &[Factor], other: &[Factor]) -> bool {
        let mut lists = [self.axes(one), self.axes(other)];
        // The factors behind the last end of a factor that both have, and how
        // many elements they are.
        let (mut apart, mut elements) = (vec![], [1, 1]);
        loop {
            // An axis that both have further out was split too.
            lists = lists.map(|list| self.axes(&list));
            let [Some(&a), Some(&b)] = lists.each_ref().map(|list| list.last()) else {
                break;
            };
            let lengths = [self.length(a), self.length(b)];
            let nests = lengths[0] % lengths[1] == 0 || lengths[1] % lengths[0] == 0;
            if elements[0] == elements[1] && nests {
                let shorter = lengths[0].min(lengths[1]);
                let [a, b] = lists.each_mut().map(|list| self.split_last(list, shorter));
                self.make_one(a, b);
                elements = [1, 1];
                continue;
            }
            let side = usize::from(elements[0] * lengths[0] > elements[1] * lengths[1]);
            apart.extend(lists[side].pop());
            elements[side] *= lengths[side];
        }
        apart.extend(lists.concat());
        self.keep_whole(&apart);
        apart.is_empty()
    }

    /// Takes the innermost `length` elements off the last axis of a list.
    fn split_last(&mut self, list: &mut Vec<Factor>, length: i64) -> Factor {
        let last = list.pop().expect("a list with an axis");
        let Node::Axis { length: all, whole } = self.nodes[last] else {
            return last;
        };
        if all == length {
            return last;
        }
        let [outer, inner] = [all / length, length].map(|length| {
            self.nodes.push(Node::Axis { length, whole });
            self.nodes.len() - 1
        });
        self.nodes[last] = Node::Split(outer, inner);
        list.push(outer);
        inner
    }

    /// Notes that a dim is the elements of another one from `start` on.
    pub fn part(&mut self, own: &[Factor], of: &[Factor], start: i64) {
        if !own.is_empty() {
            self.parts.push(Part {
                own: own.to_vec(),
                of: of.to_vec(),
                start,
            });
        }
    }

    /// How many elements a dim has.
    pub fn elements(&self, dim: &[Factor]) -> i64 {
        let axes = self.axes(dim).into_iter();
        axes.map(|axis| self.length(axis)).product()
    }

    /// Has each part be one axis of another one, with what lies inside of both the
    /// same. No tile cuts those that do not nest so.
    fn settle_parts(&mut self) -> Vec<(Factor, Factor, i64)> {
        let mut parts = std::mem::take(&mut self.parts);
        // What one part splits another one follows, until all nest.
        while parts.iter().any(|part| !self.nests(part)) {
            parts.retain(|part| self.nests(part) || self.nest(part));
        }
        let settled = parts.iter().map(|Part { own, of, start }| {
            let (own, of) = (self.axes(own), self.axes(of));
            (own[0], of[0], start / self.elements(&of[1..]))
        });
        let settled: Vec<_> = settled.collect();
        // Pieces of two results, such as codes and their scales, follow one loop.
        for (nth, &(own, of, start)) in settled.iter().enumerate() {
            for &(other, around, at) in &settled[..nth] {
                if other == own && start == at && self.elements(&[of]) == self.elements(&[around]) {
                    self.join(&[of], &[around]);
                }
            }
        }
        settled
    }

    /// Whether a part is one axis of another one, with the same inside of both.
    fn nests(&self, Part { own, of, start }: &Part) -> bool {
        let [own, of] = [own, of].map(|dim| self.axes(dim));
        own[1..] == of[1..] && start % self.elements(&of[1..]) == 0
    }

    /// Splits both so that a part nests. If they do not allow it, no tile cuts them.
    fn nest(&mut self, part: &Part) -> bool {
        let Part { own, of, start } = part;
        let lengths = [own, of].map(|dim| self.elements(dim));
        let inner = [own, of].map(|dim| self.elements(&self.axes(dim)[1..]));
        let inner = inner[0].max(inner[1]);
        if [lengths[0], lengths[1], *start]
            .iter()
            .all(|n| n % inner == 0)
        {
            let shared = self.add(inner);
            for (dim, length) in [(own, lengths[0]), (of, lengths[1])] {
                let outer = self.add(length / inner);
                self.join(dim, &[outer, shared]);
            }
        }
        let nests = self.nests(part);
        if !nests {
            self.keep_whole(&[&own[..], of].concat());
        }
        nests
    }

    fn make_one(&mut self, a: Factor, b: Factor) {
        // Splitting one of two equal axes has split the other.
        let (a, b) = (self.axes(&[a]), self.axes(&[b]));
        for (a, b) in a.into_iter().zip(b).filter(|(a, b)| a != b) {
            if let Node::Axis { whole: true, .. } = self.nodes[a] {
                self.keep_whole(&[b]);
            }
            self.nodes[a] = Node::Same(b);
        }
    }

    pub fn length(&self, axis: Factor) -> i64 {
        match self.nodes[axis] {
            Node::Axis { length, .. } => length,
            _ => 1,
        }
    }

    /// Has no tile cut them.
    pub fn keep_whole(&mut self, factors: &[Factor]) {
        for axis in self.axes(factors) {
            if let Node::Axis { whole, .. } = &mut self.nodes[axis] {
                *whole = true;
            }
        }
    }

    /// Whether two dims of a value follow one axis, as after a join of the rows and
    /// the columns of a square.
    pub fn is_diagonal(&self, dims: &Dims) -> bool {
        let mut axes = vec![];
        let factors = dims.iter().flatten();
        factors.for_each(|&factor| self.add_axes(factor, &mut axes));
        (1..axes.len()).any(|nth| axes[..nth].contains(&axes[nth]))
    }

    /// The axes, with those of `loops` first, in which a part stands for what it is a
    /// part of. No tile cuts another one, nor one that two dims of a value follow.
    /// `all` are the dims of the values on chip.
    pub fn finish<'a>(
        mut self,
        loops: &Dims,
        is_fixed: bool,
        all: impl IntoIterator<Item = &'a Dims>,
    ) -> Axes {
        let parts = self.settle_parts();
        let mut outside: HashMap<Factor, Vec<Factor>> = HashMap::new();
        for dims in all {
            let mut known: Vec<Factor> = vec![];
            for dim in dims {
                let axes = self.axes(dim);
                for (nth, &axis) in axes.iter().enumerate() {
                    outside.entry(axis).or_default().extend(&axes[..nth]);
                    if known.contains(&axis) {
                        self.keep_whole(&[axis]);
                    }
                }
                known.extend(axes);
            }
        }
        // A part of two values follows the one on chip: the pieces of a result can be
        // stored in any order.
        let mut around: HashMap<Factor, (Factor, i64)> = HashMap::new();
        let fixed = if is_fixed {
            self.axes(&loops.concat())
        } else {
            vec![]
        };
        let mut again: HashMap<Factor, Vec<i64>> = HashMap::new();
        for (own, of, start) in parts {
            let of = self.axes(&[of])[0];
            if fixed.contains(&own) {
                if outside.contains_key(&of) {
                    self.keep_whole(&[own, of]);
                }
                continue;
            }
            let known = around.get(&own).copied();
            match known.filter(|(known, _)| outside.contains_key(known)) {
                None => drop(around.insert(own, (of, start))),
                Some(known) if known.0 == of && known.1 != start => {
                    again.entry(own).or_default().push(start);
                }
                Some(known) if known != (of, start) && outside.contains_key(&of) => {
                    self.keep_whole(&[own, of, known.0]);
                }
                Some(_) => {}
            }
        }
        // The axis that a part belongs to in the end, and where it starts there.
        let root = |axis: Factor| {
            let (mut root, mut start) = (axis, 0);
            while let Some(&(of, at)) = around.get(&root) {
                (root, start) = (of, start + at);
            }
            (root, start)
        };
        // The value on chip that a part lies in, if that is a part itself.
        let inside = |axis: Factor| {
            let around = |axis: &Factor| around.get(axis).map(|&(of, _)| of);
            let mut parts = std::iter::successors(around(&axis), around);
            parts.find(|of| outside.contains_key(of) && around(of).is_some())
        };
        let mut order: Vec<Factor> = vec![];
        for axis in self.axes(&loops.concat()) {
            let (axis, _) = root(axis);
            if !order.contains(&axis) {
                order.push(axis);
            }
        }
        let loops = order.len();
        let mut place = |axis: Factor| {
            let known = order.iter().position(|&other| other == axis);
            known.unwrap_or_else(|| {
                order.push(axis);
                order.len() - 1
            })
        };
        let of = (0..self.nodes.len()).map(|factor| {
            let axes = self.axes(&[factor]).into_iter();
            axes.map(&mut place).collect()
        });
        let of: Vec<Vec<usize>> = of.collect();
        let axes = order.iter().enumerate().map(|(place, &axis)| {
            let (whole, start) = root(axis);
            let is_whole = matches!(self.nodes[axis], Node::Axis { whole: true, .. });
            let before = around.get(&axis).map_or(0, |&(of, _)| root(of).1);
            let again_at = again.remove(&axis).unwrap_or_default().into_iter();
            Axis {
                length: self.length(axis),
                whole: is_whole || whole == axis && place >= loops,
                step: 1,
                is_stack: false,
                is_held: outside.contains_key(&axis),
                outside: outside.get(&axis).map_or(vec![], |axes| {
                    axes.iter().map(|&axis| of[axis][0]).collect()
                }),
                part_of: (whole != axis).then(|| (of[whole][0], start)),
                inside: inside(axis).map(|part| of[part][0]),
                again_at: again_at.map(|at| before + at).collect(),
            }
        });
        Axes {
            axes: axes.collect(),
            loops,
            of,
        }
    }
}

/// What `op` says of its dims: which are the same, and which no tile may cut
/// because the op needs all of one at once. Gives the dims of its results. Those
/// that a reduction folds end with it (`Module::fold_of`).
///
/// `operands` has the dims of each value the op names, in that order, as the op
/// reads it: the two reads of `x` in `x + x.t()` can have different ones.
pub fn relate(
    module: &Module,
    op: OpId,
    operands: &[Dims],
    factors: &mut Factors,
) -> Result<Vec<Dims>> {
    let operation = &module[op];
    let shapes = operation.results.iter().map(|&value| module.shape(value));
    let results: Vec<Dims> = shapes.map(|shape| factors.dims(shape)).collect();
    let (Some(first), Some(result)) = (operands.first(), results.last()) else {
        return Ok(results);
    };
    if let Some(what) = module.move_of(operation)? {
        match &what {
            Move::View => {
                factors.join(&first.concat(), &result.concat());
            }
            Move::Permute(order) => {
                for (&from, to) in order.iter().zip(result) {
                    factors.join(&first[from], to);
                }
            }
            &Move::Slice {
                dim,
                start,
                step: 1,
            } => {
                for (nth, (one, other)) in first.iter().zip(result).enumerate() {
                    match nth == dim {
                        true => factors.part(other, one, start),
                        false => drop(factors.join(one, other)),
                    }
                }
            }
            Move::Slice { .. } | Move::Expand | Move::Pad { .. } => {
                let shapes = [operation.all_input_values()[0], operation.results[0]];
                let [from, to] = shapes.map(|value| module.shape(value).iter().rev());
                let dims = first.iter().rev().zip(result.iter().rev());
                for ((one, other), sizes) in dims.zip(from.zip(to)) {
                    if sizes.0 == sizes.1 {
                        factors.join(one, other);
                    } else if what != Move::Expand {
                        factors.keep_whole(&[&one[..], other].concat());
                    }
                }
            }
        }
        return Ok(results);
    }
    if let Some(Fold { dims, .. }) = module.fold_of(op)? {
        // The dims it folds are gone, or have one element.
        let is_gone = result.len() < first.len();
        let kept = first
            .iter()
            .enumerate()
            .filter(|(dim, _)| !dims.contains(dim));
        for (nth, (dim, from)) in kept.enumerate() {
            factors.join(from, &result[if is_gone { nth } else { dim }]);
        }
        return Ok(results);
    }
    if let Some(pool) = operation.target.schema().pool {
        // A tile of the image is what the windows of a tile reach.
        let image = sides(pool.order, first.len())?;
        for (dim, (from, to)) in first.iter().zip(result).enumerate() {
            if !image.contains(&dim) {
                factors.join(from, to);
            }
        }
        factors.keep_whole(&image.map(|dim| &first[dim][..]).concat());
        return Ok(results);
    }
    let matrix = module.matrix(op)?;
    let place = |dim: i64| dim.rem_euclid(first.len().max(1) as i64) as usize;
    match operation.target {
        ops::CAT => {
            let joined = place(operation.arg("dim")?);
            let mut start = 0;
            for (&(_, piece), dims) in operation.named_values().iter().zip(operands) {
                for (dim, (from, to)) in dims.iter().zip(result).enumerate() {
                    match dim == joined {
                        // A piece of one element follows no loop.
                        true if from.is_empty() => factors.keep_whole(to),
                        true => factors.part(from, to, start),
                        false => drop(factors.join(from, to)),
                    }
                }
                start += module.shape(piece)[joined];
            }
            return Ok(results);
        }
        ops::SOFTMAX | ops::LOG_SOFTMAX_ => {
            factors.keep_whole(&first[place(operation.arg("dim")?)]);
        }
        ops::TOPK => {
            // Its results have as many of the last dim as it finds.
            let (last, kept) = first.split_last().expect("a value with dims");
            factors.keep_whole(last);
            for dims in &results {
                kept.iter().zip(dims).for_each(|(from, to)| {
                    factors.join(from, to);
                });
                factors.keep_whole(&dims[kept.len()]);
            }
            return Ok(results);
        }
        ops::EMBEDDING | ops::INDEX => {
            // The dims of the positions, then those of a row of the table.
            let (places, row) = result.split_at(operands[1].len());
            for (from, to) in operands[1].iter().zip(places) {
                factors.join(from, to);
            }
            if row.len() > 1 {
                factors.keep_whole(&row.concat());
            }
            return Ok(results);
        }
        ops::GROUP_NORM => {
            let groups: i64 = operation.arg("num_groups")?;
            let channels = module.shape(operation.all_input_values()[0])[1];
            let group = factors.add(channels / groups);
            let outer = factors.add(groups);
            factors.join(&first[1], &[outer, group]);
            factors.keep_whole(&[&[group][..], &first[2..].concat()].concat());
            for (from, to) in first.iter().zip(result) {
                factors.join(from, to);
            }
            for dims in &operands[1..] {
                factors.join(&dims.concat(), &first[1]);
            }
            return Ok(results);
        }
        ops::CONV1D => {
            // Of a depthwise one, a channel of the result comes from the same of the image,
            // with a bias of its own.
            let positions = 2;
            factors.join(&first[0], &result[0]);
            factors.join(&first[1], &result[1]);
            factors.join(&operands[1][0], &result[1]);
            factors.keep_whole(&[&first[positions][..], &result[positions]].concat());
            factors.keep_whole(&operands[1][1..].concat());
            if let Some(bias) = operands.get(2) {
                factors.join(&bias[0], &result[1]);
            }
            return Ok(results);
        }
        ops::LAYER_NORM | ops::RMS_NORM => {
            let normalized: Vec<i64> = operation.arg("normalized_shape")?;
            factors.keep_whole(&first[first.len() - normalized.len()..].concat());
        }
        _ => {}
    }
    let values = operation.named_values();
    let read = values.iter().zip(operands);
    let read = read.filter(|&(&(_, value), _)| !operation.is_table(value));
    if let Some(matrix) = &matrix {
        let both = module.matrix_operands(op).expect("a matrix op");
        let [input, weight] = both.map(|place| &operands[place]);
        relate_matrix(module, op, matrix, [input, weight], result, factors)?;
        let [.., order] = &matrix.orders;
        for (&(name, value), dims) in read {
            // A scale stands for a block of its operand, a bias for a feature.
            let (of, whole) = match name {
                "input_scale" => (module.shape(matrix.input), input),
                "weight_scale" => (module.shape(matrix.weight), weight),
                "bias" => {
                    let Some(features) = place_of(order, 'n', result.len()) else {
                        return fail("a bias of no features");
                    };
                    factors.join(&dims.concat(), &result[features]);
                    continue;
                }
                _ => continue,
            };
            follow(module.shape(value), dims, of, whole, factors);
        }
        return Ok(results);
    }
    // Every other op computes element by element. The arrays of the outliers that a
    // quantize sets aside have no dims in common with its input.
    let arrays = match operation.target {
        ops::QUANTIZE_MX_OUTLIER => OUTLIER_ARRAYS,
        _ => 0,
    };
    let mut made = operation.results.iter().zip(&results).skip(arrays);
    let whole = made.next_back().map(|(&value, _)| module.shape(value));
    let whole = whole.unwrap_or_default();
    for (&(_, value), dims) in read {
        follow(module.shape(value), dims, whole, result, factors);
    }
    for (&value, dims) in made {
        // Its scale is computed from all of a block at once.
        for (dim, own) in result.iter().rev().zip(dims.iter().rev()) {
            if own.is_empty() {
                factors.keep_whole(dim);
            }
        }
        follow(module.shape(value), dims, whole, result, factors);
    }
    Ok(results)
}

/// Has the dims of a value of this shape follow those of a `whole` one, the last
/// with the last. Where a dim is shorter, one element stands for a block.
fn follow(shape: &[i64], dims: &Dims, whole: &[i64], of: &Dims, factors: &mut Factors) {
    let sizes = shape.iter().rev().zip(whole.iter().rev());
    let dims = dims.iter().rev().zip(of.iter().rev());
    for ((&size, &all), (own, dim)) in sizes.zip(dims).filter(|((size, _), _)| **size > 1) {
        if all % size != 0 {
            factors.keep_whole(&[&own[..], dim].concat());
            continue;
        }
        let mut own = own.clone();
        if size < all {
            own.push(factors.add(all / size));
            factors.keep_whole(&own[own.len() - 1..]);
        }
        factors.join(&own, dim);
    }
}

/// The dims of a matrix op's two operands: what is summed over is the same in both and
/// ends, rows and features go on in the result, and so do the batch dims.
fn relate_matrix(
    module: &Module,
    op: OpId,
    matrix: &Matrix,
    [input, weight]: [&Dims; 2],
    result: &Dims,
    factors: &mut Factors,
) -> Result<()> {
    let [of_input, of_weight, of_result] = &matrix.orders;
    let of = |dims: &Dims, order: &str, letter| {
        place_of(order, letter, dims.len()).map(|dim| dims[dim].clone())
    };
    let summed =
        [of(input, of_input, 'k'), of(weight, of_weight, 'k')].map(Option::unwrap_or_default);
    let channels = of(result, of_result, 'n').unwrap_or_default();
    match matrix.groups(module) {
        1 => drop(factors.join(&summed[0], &summed[1])),
        // Of a depthwise one, a channel comes from the same one of the image.
        _ if summed[1].is_empty() && summed[0].len() == channels.len() => {
            factors.join(&summed[0], &channels);
        }
        _ => {
            let own = of(weight, of_weight, 'n').unwrap_or_default();
            factors.keep_whole(&[&summed[0][..], &summed[1], &own].concat());
        }
    }
    for (dims, order) in [(weight, of_weight), (input, of_input)] {
        for letter in ['n', 'r', 'b'] {
            if let (Some(own), Some(dim)) = (of(dims, order, letter), of(result, of_result, letter))
            {
                factors.join(&own, &dim);
            }
        }
    }
    if let Some(taps) = module.taps(op)? {
        let is_even = taps.cuts_evenly(module.images(op)?[0]);
        for ((letter, stride), is_even) in ['h', 'w'].into_iter().zip(taps.stride).zip(is_even) {
            let [window, image] = [of(weight, of_weight, letter), of(input, of_input, letter)];
            factors.keep_whole(&window.unwrap_or_default());
            let image = image.unwrap_or_default();
            // Else a tile of the image is what the windows of a tile reach.
            if !is_even {
                factors.keep_whole(&image);
                continue;
            }
            let part = factors.dims(&[stride]).concat();
            factors.keep_whole(&part);
            let made = of(result, of_result, letter).unwrap_or_default();
            factors.join(&image, &[&made[..], &part].concat());
        }
        return Ok(());
    }
    // A batch dim of one element is repeated.
    let ahead = |dims: &Dims, order: &str| dims[..dims.len() - order.len()].to_vec();
    let around = ahead(result, of_result);
    for batch in [ahead(input, of_input), ahead(weight, of_weight)] {
        for (own, dim) in batch.iter().rev().zip(around.iter().rev()) {
            if !own.is_empty() {
                factors.join(own, dim);
            }
        }
    }
    Ok(())
}

pub struct Axis {
    pub length: i64,
    /// No tile cuts it.
    pub whole: bool,
    /// A tile that cuts it holds a multiple of so many.
    pub step: i64,
    /// Whether a tile has a share of each of its parts, not a run of its elements.
    pub is_stack: bool,
    /// Whether it is a dim, or a part of one, of a value on chip. Else only pieces of
    /// it are.
    pub is_held: bool,
    /// The axes that stand outside of it in a dim. A tile that has several elements
    /// of one of them and cuts this one is no block.
    pub outside: Vec<usize>,
    /// The axis that it is a part of, and where it starts there.
    pub part_of: Option<(usize, i64)>,
    /// The part on chip that it lies inside of: a piece of a cat that is a piece of another.
    pub inside: Option<usize>,
    /// The other places where it starts there, if an op reads several parts together. Only a
    /// stack can be cut then.
    pub again_at: Vec<i64>,
}

pub struct Axes {
    /// Those that give the loops first, the outermost first.
    pub axes: Vec<Axis>,
    pub loops: usize,
    /// By factor, the axes it is made of.
    of: Vec<Vec<usize>>,
}

impl Axes {
    pub fn of<'a>(&'a self, dim: &'a [Factor]) -> impl Iterator<Item = usize> + 'a {
        dim.iter().flat_map(|&factor| &self.of[factor]).copied()
    }

    /// The dims with the innermost one split in two: behind its first axis, behind its
    /// second one, and so on.
    pub fn with_rows_apart(&mut self, dims: &Dims) -> Vec<Dims> {
        let Some(row) = dims.iter().rposition(|dim| !dim.is_empty()) else {
            return vec![];
        };
        let axes: Vec<usize> = self.of(&dims[row]).collect();
        let split = |ahead| {
            let mut apart = dims.clone();
            apart.splice(
                row..=row,
                self.split_at(&axes, ahead).map(|part| vec![part]),
            );
            apart
        };
        (1..axes.len()).map(split).collect()
    }

    /// The dims with every axis in a dim of its own, and how many elements each has.
    pub fn split(&mut self, dims: &Dims) -> (Dims, Vec<i64>) {
        let (mut apart, mut shape) = (vec![], vec![]);
        for dim in dims {
            let axes: Vec<usize> = self.of(dim).collect();
            if axes.is_empty() {
                apart.push(vec![]);
                shape.push(1);
            }
            for axis in axes {
                self.of.push(vec![axis]);
                apart.push(vec![self.of.len() - 1]);
                shape.push(self.axes[axis].length);
            }
        }
        (apart, shape)
    }

    /// The first so many axes of a dim, and the others.
    pub fn split_at(&mut self, axes: &[usize], ahead: usize) -> [Factor; 2] {
        let (outer, inner) = axes.split_at(ahead);
        self.of.extend([outer.to_vec(), inner.to_vec()]);
        [self.of.len() - 2, self.of.len() - 1]
    }

    /// The parts of an axis that are on chip and where each starts, the first one
    /// first, and one ahead of those that lie inside of it.
    pub fn parts(&self, axis: usize) -> Vec<(usize, i64)> {
        let parts = self
            .axes
            .iter()
            .enumerate()
            .filter(|(_, part)| part.is_held);
        let own = parts.filter_map(|(part, own)| match own.part_of {
            Some((of, start)) if of == axis => Some((part, start, &own.again_at)),
            _ => None,
        });
        let own = own.flat_map(|(part, start, again)| {
            let starts = again.iter().copied().chain([start]);
            starts.map(move |start| (part, start))
        });
        let mut own: Vec<_> = own.collect();
        own.sort_by_key(|&(part, start)| (start, Reverse(self.axes[part].length)));
        own
    }

    /// Whether tiles of this size cut a part evenly, and all that lies inside of it on chip.
    fn is_cut(&self, part: usize, size: i64) -> bool {
        let whole = &self.axes[part];
        let start = |axis: &Axis| axis.part_of.map_or(0, |(_, start)| start);
        let own = self.axes.iter().enumerate();
        let mut inside = own.filter(|(_, own)| own.is_held && own.inside == Some(part));
        !whole.whole
            && whole.length % size == 0
            && inside.all(|(nth, own)| {
                let is_even = (start(own) - start(whole)) % size == 0;
                is_even && own.again_at.is_empty() && self.is_cut(nth, size)
            })
    }
}

/// The steps of some loops on which a tile holds a part of what they step over.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Span {
    pub loops: Loops,
    pub first: i64,
    /// The one behind the last.
    pub end: i64,
}

/// The axes under a tile.
pub struct Tiled<'a> {
    pub axes: &'a Axes,
    /// By axis: the elements of a tile, the loop that brings others, and of a part
    /// the steps that do.
    sizes: Vec<i64>,
    loops: Vec<Loops>,
    spans: Vec<Option<Span>>,
    /// The loops of the nest, the outermost first: the axis each cuts, and its steps.
    pub nest: Vec<(usize, i64)>,
}

impl<'a> Tiled<'a> {
    /// A tile has so many elements of each axis that gives a loop. The loops stand in
    /// this order, which has each such axis once.
    pub fn new(axes: &'a Axes, tile: &[i64], order: &[usize]) -> Self {
        let whole = |axis: &Axis| axis.length;
        let mut tiled = Self {
            axes,
            sizes: axes.axes.iter().map(whole).collect(),
            loops: vec![Loops::default(); axes.axes.len()],
            spans: vec![None; axes.axes.len()],
            nest: vec![],
        };
        for &axis in order
            .iter()
            .filter(|&&axis| tile[axis] < axes.axes[axis].length)
        {
            let own = &axes.axes[axis];
            let position = tiled.nest.len();
            let mut steps = own.length / tile[axis];
            (tiled.sizes[axis], tiled.loops[axis]) = (tile[axis], Loops::one(position));
            if own.is_stack {
                for (part, _) in axes.parts(axis) {
                    tiled.sizes[part] = axes.axes[part].length / steps;
                    tiled.loops[part] = Loops::one(position);
                }
                tiled.nest.push((axis, steps));
                continue;
            }
            if !own.is_held {
                // Each piece has steps of its own.
                steps = 0;
            }
            for (part, start) in axes.parts(axis) {
                // One that a tile does not cut evenly takes a single step, and so does what
                // lies inside of it.
                let length = axes.axes[part].length;
                let around = axes.axes[part].inside.filter(|_| !own.is_held);
                let is_around_whole = around.is_some_and(|around| tiled.loops[around].is_empty());
                let is_cut = !is_around_whole && axes.is_cut(part, tile[axis]);
                let size = if is_cut { tile[axis] } else { length };
                let first = match around {
                    _ if own.is_held => start / size,
                    None => steps,
                    Some(around) => {
                        let ahead = start - axes.axes[around].part_of.map_or(0, |(_, at)| at);
                        let ahead = if is_around_whole { 0 } else { ahead / size };
                        ahead + tiled.spans[around].map_or(0, |span| span.first)
                    }
                };
                let end = first + length / size;
                tiled.sizes[part] = size;
                if end - first > 1 {
                    tiled.loops[part] = Loops::one(position);
                }
                tiled.spans[part] = Some(Span {
                    loops: Loops::one(position),
                    first,
                    end,
                });
                if !own.is_held && around.is_none() {
                    steps = end;
                }
            }
            tiled.nest.push((axis, steps));
        }
        tiled
    }

    pub fn size(&self, dim: &[Factor]) -> i64 {
        self.axes.of(dim).map(|axis| self.sizes[axis]).product()
    }
    /// How many elements of an axis a tile has.
    pub fn size_of(&self, axis: usize) -> i64 {
        self.sizes[axis]
    }
    /// The axis of a dim of which each step has a share of every part.
    pub fn stack(&self, dim: &[Factor]) -> Option<usize> {
        let is_cut = |axis: &usize| self.axes.axes[*axis].is_stack && !self.loops[*axis].is_empty();
        self.axes.of(dim).find(is_cut)
    }
    /// The loops that bring a dim other elements.
    pub fn loops(&self, dim: &[Factor]) -> Loops {
        let axes = self.axes.of(dim);
        axes.fold(Loops::default(), |all, axis| all.with(self.loops[axis]))
    }
    /// Whether the elements of a dim that a step has follow on each other: no loop cuts an axis
    /// that lies inside of one of which the tile has several.
    pub fn is_box(&self, dim: &[Factor]) -> bool {
        let mut has_several = false;
        self.axes.of(dim).all(|axis| {
            // Of a slice that is only stored, a tile has what it has of the whole axis.
            let own = &self.axes.axes[axis];
            let of = own.part_of.filter(|_| !own.is_held);
            let axis = of.map_or(axis, |(of, _)| of);
            let is_cut = has_several && !self.loops[axis].is_empty();
            has_several |= self.sizes[axis] > 1;
            !is_cut
        })
    }
    /// Whether the steps go along a dim, as a copy counts them: the loops of its axes stand in
    /// their order. The channels of an image can lie outside of its rows, and a conv sums over
    /// them in the loop inside.
    pub fn goes_along(&self, dim: &[Factor]) -> bool {
        let loops: Vec<usize> = self
            .axes
            .of(dim)
            .flat_map(|axis| self.loops[axis].iter())
            .collect();
        loops.is_sorted()
    }
    /// The steps that have elements of a dim, if not all do.
    pub fn span(&self, dim: &[Factor]) -> Option<Span> {
        self.axes.of(dim).find_map(|axis| self.spans[axis])
    }
    /// How far ahead of the first element of a dim its block on the first step of all
    /// would start.
    pub fn ahead(&self, dim: &[Factor]) -> i64 {
        let axes: Vec<usize> = self.axes.of(dim).collect();
        // A step of an axis passes all that lies inside of it.
        let (mut ahead, mut inside) = (0, 1);
        for &axis in axes.iter().rev() {
            if let Some(span) = self.spans[axis].filter(|_| !self.loops[axis].is_empty()) {
                ahead += span.first * self.sizes[axis] * inside;
            }
            inside *= self.axes.axes[axis].length;
        }
        ahead
    }
    pub fn dim(&self, dim: &[Factor]) -> Dim {
        Dim {
            size: self.size(dim),
            loops: self.loops(dim),
            ..Dim::default()
        }
    }
}

impl Axis {
    /// The sizes of a tile along it, the largest first. `parts` are its own.
    pub fn sizes(&self, parts: &[&Axis]) -> Vec<i64> {
        let is_even = |size: &i64| size % self.step == 0;
        let divides = |length: i64| (1..length).rev().filter(move |size| length % size == 0);
        let mut sizes = vec![self.length];
        let is_whole = |part: &&Axis| part.whole || !self.is_stack && !part.again_at.is_empty();
        if self.whole || self.is_held && parts.iter().any(is_whole) {
            return sizes;
        }
        if self.is_stack {
            let shares = |size: &i64| {
                let steps = self.length / size;
                let mut lengths = parts.iter().map(|part| part.length);
                lengths.all(|length| length % steps == 0 && length / steps % self.step == 0)
            };
            sizes.extend(divides(self.length).filter(shares));
            return sizes;
        }
        if self.is_held {
            // A tile ends where a part starts or ends.
            let edges = parts.iter().flat_map(|part| {
                let start = part.part_of.map_or(0, |(_, start)| start);
                [start, start + part.length]
            });
            let is_apart = |size: &i64| edges.clone().all(|edge| edge % size == 0);
            sizes.extend(divides(self.length).filter(is_even).filter(is_apart));
            return sizes;
        }
        for part in parts.iter().filter(|part| !part.whole) {
            sizes.push(part.length);
            sizes.extend(divides(part.length).filter(is_even));
        }
        sizes.sort_unstable_by_key(|size| std::cmp::Reverse(*size));
        sizes.dedup();
        sizes
    }
}
