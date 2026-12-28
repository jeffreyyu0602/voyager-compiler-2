//! Where the elements of an operand lie, read off its type: the `.ap(..)` of NKI (`nki.md`,
//! "Tiles and access patterns").
use crate::backend::trainium::dialect::PARTITIONS;
use crate::backend::trainium::instructions::columns_within;
use crate::codegen::ir::module::{fail, Result};
use crate::codegen::plan::ceil;
use std::fmt::{self, Display};
use std::ops::Range;

/// A number that the kernel computes: variables, each so many times, and a constant.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sum {
    pub constant: i64,
    pub terms: Vec<(String, i64)>,
    /// A number that only the chip knows, times so many: a tile of one element, or the index
    /// of a loop that ends there.
    pub on_chip: Option<(String, i64)>,
}

impl Sum {
    pub fn add(&mut self, other: &Self, times: i64) {
        self.constant += other.constant * times;
        for (name, count) in &other.terms {
            let known = self.terms.iter_mut().find(|own| own.0 == *name);
            match known {
                Some(own) => own.1 += count * times,
                None => self.terms.push((name.clone(), count * times)),
            }
        }
        self.terms.retain(|own| own.1 != 0);
        let own = other.on_chip.clone();
        let own = own.map(|(name, count)| (name, count * times));
        self.on_chip = self.on_chip.take().or(own);
    }

    pub fn plus(&self, constant: i64) -> Self {
        Self {
            constant: self.constant + constant,
            ..self.clone()
        }
    }

    /// Each count in another unit; None if it is no whole number of them.
    fn in_units(&self, of: i64) -> Option<Self> {
        let is_whole = self.terms.iter().all(|(_, count)| count % of == 0);
        let is_whole = is_whole && self.on_chip.is_none();
        let terms = self.terms.iter();
        let terms = terms.map(|(name, count)| (name.clone(), count / of));
        is_whole.then(|| Self {
            constant: self.constant / of,
            terms: terms.collect(),
            on_chip: None,
        })
    }
}

impl From<i64> for Sum {
    fn from(constant: i64) -> Self {
        Self {
            constant,
            ..Self::default()
        }
    }
}

impl Display for Sum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut parts: Vec<String> = self
            .terms
            .iter()
            .map(|(name, count)| match count {
                1 => name.clone(),
                _ => format!("{name} * {count}"),
            })
            .collect();
        if self.constant != 0 || parts.is_empty() {
            parts.push(self.constant.to_string());
        }
        match parts.len() {
            1 if self.terms.is_empty() => write!(f, "{}", parts[0]),
            _ => write!(f, "({})", parts.join(" + ")),
        }
    }
}

/// A tile as the partitions hold it: `rows` of so many elements, each `copies` times.
#[derive(Clone, Debug)]
pub struct Tile {
    /// The variable, with the slot.
    pub name: String,
    pub rows: i64,
    pub row: i64,
    pub copies: i64,
    /// From a row to the one 128 further on, which lies behind it on its partition.
    pub pitch: i64,
    /// Where it starts on each partition, if it is a part of a bank of PSUM.
    pub first: i64,
}

impl Tile {
    /// The partitions it lies on.
    pub fn partitions(&self) -> i64 {
        (self.rows * self.copies).min(PARTITIONS)
    }
    /// The elements that a partition holds.
    pub fn width(&self) -> i64 {
        ceil(self.rows, PARTITIONS) * self.pitch
    }
}

/// So many elements of a dim, and how far apart they lie.
pub type Dim = (i64, i64);

/// An operand as an instruction works through it: what lies along the partitions, and what
/// along each.
#[derive(Clone, Debug)]
pub struct Access {
    pub tile: Tile,
    offset: Sum,
    /// In elements of the tile as `rows` one behind the other.
    rows: Vec<Dim>,
    pub columns: Vec<Dim>,
}

impl Access {
    /// An operand of these `dims`, which its op sees in these `sizes`, with so many elements
    /// along a partition. A dim that it lacks, or has once, is repeated. `again`: how often
    /// the op computes its rows, for a tile that lies on the partitions so often.
    pub fn new(
        tile: Tile,
        offset: Sum,
        dims: &[Dim],
        sizes: &[i64],
        columns: i64,
        again: i64,
    ) -> Result<Self> {
        let mut own = dims.iter().rev();
        let mut seen = vec![];
        for &size in sizes.iter().rev() {
            seen.push(match own.next() {
                None | Some((1, _)) => (size, 0),
                Some(&(count, step)) if count == size => (count, step),
                Some(_) => return fail("an operand of other sizes than its op"),
            });
        }
        seen.reverse();
        let (mut rows, mut along) = (vec![], vec![]);
        let mut left = columns;
        for (count, step) in joined(seen).into_iter().rev() {
            // A dim can lie on both sides.
            let inner = count.min(left);
            if left % inner != 0 || count % inner != 0 {
                return fail("a dim that the partitions cut unevenly");
            }
            left /= inner;
            along.push((inner, step));
            rows.push((count / inner, step * inner));
        }
        rows.push((again, 0));
        rows.reverse();
        along.reverse();
        Ok(Self {
            tile,
            offset,
            rows: joined(rows),
            columns: joined(along),
        })
    }

    /// The rows, all together.
    pub fn count(&self) -> i64 {
        self.rows.iter().map(|dim| dim.0).product()
    }

    /// Whether it has one value for each row.
    pub fn is_value(&self) -> bool {
        self.columns.iter().all(|dim| dim.1 == 0)
    }

    /// The operand on the `nth` 128 rows, `.ap(..)`; of the columns those that `part` names,
    /// from one on, so many. One value a row stands alone.
    pub fn text(&self, nth: i64, part: Option<(i64, i64)>) -> Result<String> {
        let (columns, ahead) = match part {
            _ if self.is_value() => (vec![], 0),
            None => (self.columns.clone(), 0),
            Some((first, count)) => cut(&self.columns, first, count)?,
        };
        self.pattern(nth, &columns, ahead)
    }

    /// The same of a factor of a matmul, or of two that TensorE takes at once: these 128 rows
    /// and the next ones.
    pub fn factor(&self, nth: i64, is_pair: bool, part: (i64, i64)) -> Result<String> {
        let (mut columns, ahead) = match self.is_value() {
            true => (vec![(1, 0)], 0),
            false => cut(&self.columns, part.0, part.1)?,
        };
        if is_pair {
            columns.insert(0, (2, PARTITIONS * self.tile.row));
        }
        self.pattern(nth, &columns, ahead)
    }

    /// The same of an image: of each row of the tile the elements that one tap has, by `dims`.
    pub fn tapped(&self, nth: i64, is_pair: bool, dims: [Dim; 2], ahead: i64) -> Result<String> {
        let pair = is_pair.then_some((2, PARTITIONS * self.tile.row));
        // One element has no step.
        let dims = dims.map(|(count, step)| (count, if count > 1 { step } else { 0 }));
        let dims: Vec<Dim> = pair.into_iter().chain(dims).collect();
        self.pattern(nth, &dims, ahead)
    }

    /// Which of the columns come from so many of a row of the tile, from one on; None if none
    /// do.
    pub fn columns_from(&self, first: i64, count: i64) -> Result<Option<(i64, i64)>> {
        let offset = self.offset.constant % self.tile.row;
        match columns_within(offset, &self.columns, first, count) {
            Some(own) => Ok(own),
            None => fail("a repeated row that several slices hold"),
        }
    }

    /// Which of its blocks of 128 rows is this one of the tile, and how many rows it has; None
    /// if none is.
    pub fn rows_from(&self, block: i64) -> Result<Option<(i64, i64)>> {
        let row = |nth: i64| self.row_at(nth) / self.tile.row;
        for nth in 0..ceil(self.count(), PARTITIONS) {
            let first = nth * PARTITIONS;
            let count = (self.count() - first).min(PARTITIONS);
            let is_run = (0..count).all(|on| row(first + on) == row(first) + on);
            if !is_run || row(first) % PARTITIONS != 0 {
                return fail("what rides reads rows of several slices");
            }
            if row(first) == block * PARTITIONS {
                return Ok(Some((nth, count)));
            }
        }
        Ok(None)
    }

    /// The block of 128 rows of the tile that is the `nth` of its own.
    pub fn block_at(&self, nth: i64) -> i64 {
        self.row_at(nth * PARTITIONS) / self.tile.row / PARTITIONS
    }

    /// The first element of a row, among those of the tile.
    fn row_at(&self, mut row: i64) -> i64 {
        let steps = self.rows.iter().rev().map(|&(size, step)| {
            let own = row % size * step;
            row /= size;
            own
        });
        steps.sum::<i64>() + self.offset.constant
    }

    /// The operand on so many `rows` of the tile that its value goes to, the first ones of the
    /// `nth` 128 there.
    pub fn as_written(
        &self,
        mut written: Self,
        nth: i64,
        rows: i64,
        part: (i64, i64),
    ) -> Result<String> {
        if !matches!(written.columns[..], [] | [(_, 1)]) {
            return fail("a value read in parts from a tile that holds it apart");
        }
        let count = nth * PARTITIONS + rows;
        if written.count() > count {
            let [(all, _)] = &mut written.rows[..] else {
                return fail("some rows of a tile that holds them apart");
            };
            *all = count;
        }
        written.offset.constant += self.offset.constant % self.tile.row;
        written.columns = self.columns.clone();
        written.text(nth, Some(part))
    }

    /// The operand on so many rows, where `held` has their columns from one on.
    pub fn in_slice(&self, held: &Tile, rows: i64, from: i64, part: (i64, i64)) -> Result<String> {
        if !self.offset.terms.is_empty() {
            return fail("what rides reads a window that moves");
        }
        let (columns, ahead) = match self.columns.is_empty() {
            true => (vec![(1, 1)], 0),
            false => cut(&self.columns, part.0, part.1)?,
        };
        let columns = columns.iter().map(|&(count, step)| (step, count));
        let pattern: Vec<Dim> = [(held.width(), rows)].into_iter().chain(columns).collect();
        let offset = held.first + self.offset.constant % self.tile.row + ahead - from;
        Ok(ap(&held.name, &pattern, &offset.into()))
    }

    /// The same for an instruction that works on several `blocks` of 128 rows: `dims` as `ap`
    /// takes them. Of the last block it also takes the partitions that hold no row.
    pub fn on_partitions(
        &self,
        blocks: Range<i64>,
        partitions: i64,
        dims: &[Dim],
        ahead: i64,
    ) -> Result<String> {
        let row = self.tile.row;
        let first = blocks.start * PARTITIONS;
        let count = (blocks.end * PARTITIONS).min(self.count()) - first;
        let start = self.row_at(first);
        let (top, column) = (start / row, start % row);
        let is_run = (0..count).all(|nth| self.row_at(first + nth) == start + nth * row);
        let is_dense = self.is_value() || self.columns.iter().all(|dim| *dim == (dim.0, 1));
        if self.tile.copies > 1 || !is_run || !is_dense || top % PARTITIONS != 0 {
            return fail("an instruction on blocks of rows that do not follow on each other");
        }
        let offset = self.offset_of(top, column)?;
        let pattern = [&[(self.tile.width(), partitions)], dims].concat();
        Ok(ap(&self.tile.name, &pattern, &offset.plus(ahead)))
    }

    /// Where a column of a row lies in the tile, with what moves the window that it is of.
    fn offset_of(&self, top: i64, column: i64) -> Result<Sum> {
        let row = self.tile.row;
        let (on, block) = match self.tile.copies > 1 {
            true => (0, 0),
            false => (top % PARTITIONS, top / PARTITIONS),
        };
        let mut offset = Sum::from(block * self.tile.pitch + column + on * self.tile.width());
        let moved = Sum {
            constant: 0,
            ..self.offset.clone()
        };
        if !moved.terms.is_empty() {
            let is_inside = moved.terms.iter().all(|own| own.1 < row);
            let moved = match is_inside {
                true => Some(moved),
                // Whole blocks of 128 rows.
                false => moved.in_units(PARTITIONS),
            };
            let Some(moved) = moved else {
                return fail("a window of rows that moves on the partitions");
            };
            offset.add(&moved, 1);
        }
        Ok(offset)
    }

    /// The same with these dims along a partition, from the column `ahead` on.
    pub fn pattern(&self, nth: i64, columns: &[Dim], ahead: i64) -> Result<String> {
        let first = nth * PARTITIONS;
        let count = (self.count() - first).min(PARTITIONS);
        let row_at = |row| self.row_at(row);
        let Tile { rows, row, .. } = self.tile;
        let start = row_at(first);
        let (top, column) = (start / row, start % row);
        // From one row of the instruction to the next the partition is the next one.
        let place = |nth: i64| {
            let own = row_at(first + nth);
            (own / row, own % row)
        };
        let is_copied = self.tile.copies > 1;
        let lies = |nth: i64| match place(nth) {
            (_, own) if own != column => false,
            (own, _) if is_copied => own % rows == nth % rows,
            (own, _) => own == top + nth && top % PARTITIONS + nth < PARTITIONS,
        };
        if !(0..count).all(lies) {
            return fail("rows on other partitions than those that compute on them");
        }
        let offset = self.offset_of(top, column)?.plus(ahead);
        let step = |step: i64| match step < row {
            true => Some(step),
            false => (step % (PARTITIONS * row) == 0)
                .then(|| step / (PARTITIONS * row) * self.tile.pitch),
        };
        let mut pattern = vec![(self.tile.width(), count)];
        for &(size, own) in columns {
            // The step of one element is as good as any.
            let Some(own) = step(own).or((size == 1).then_some(1)) else {
                return fail("elements of a row on several partitions");
            };
            pattern.push((own, size));
        }
        if columns.is_empty() {
            pattern.push((1, 1));
        }
        Ok(ap(&self.tile.name, &pattern, &offset))
    }
}

/// An access pattern: the step and how many, for each dim.
pub fn ap(name: &str, pattern: &[Dim], offset: &Sum) -> String {
    let dims = pattern
        .iter()
        .map(|(step, count)| format!("[{step}, {count}]"));
    let dims = dims.collect::<Vec<_>>().join(", ");
    // NKI takes such a number along the first dim of a tensor.
    let own = offset.on_chip.as_ref();
    let own = own.map(|(own, _)| format!(", scalar_offset={own}, indirect_dim=0"));
    let own = own.unwrap_or_default();
    format!("{name}.ap(pattern=[{dims}], offset={offset}{own})")
}

/// The dims without those of one element, and those joined that go on in each other.
pub fn joined(dims: Vec<Dim>) -> Vec<Dim> {
    let mut kept: Vec<Dim> = vec![];
    for (count, step) in dims.into_iter().filter(|dim| dim.0 > 1) {
        match kept.last_mut() {
            Some((outer, apart)) if *apart == count * step => {
                (*outer, *apart) = (*outer * count, step);
            }
            _ => kept.push((count, step)),
        }
    }
    kept
}

/// So many of the elements that `dims` have together, from one on: a part of one dim, for one
/// element of each dim outside of it.
fn cut(dims: &[Dim], first: i64, count: i64) -> Result<(Vec<Dim>, i64)> {
    let all: i64 = dims.iter().map(|dim| dim.0).product();
    if (first, count) == (0, all) {
        return Ok((dims.to_vec(), 0));
    }
    let [(_, step), inner @ ..] = dims else {
        return fail("a part of one element");
    };
    let inside: i64 = inner.iter().map(|dim| dim.0).product();
    let nth = first / inside;
    if count < inside && (first + count - 1) / inside == nth {
        let (own, ahead) = cut(inner, first % inside, count)?;
        return Ok((own, nth * step + ahead));
    }
    if first % inside != 0 || count % inside != 0 {
        return fail("a part of a row that is no run of its dims");
    }
    let own = [&[(count / inside, *step)], inner].concat();
    Ok((own, first / inside * step))
}

/// Gives all operands of an instruction the same dims along a partition: an instruction
/// takes them only so.
pub fn split_alike(operands: &mut [Access]) -> Result<()> {
    let mut ends: Vec<i64> = vec![];
    for own in operands.iter().filter(|own| !own.is_value()) {
        let mut inside = 1;
        for &(count, _) in own.columns.iter().rev() {
            inside *= count;
            ends.push(inside);
        }
    }
    ends.sort_unstable();
    ends.dedup();
    if ends.windows(2).any(|pair| pair[1] % pair[0] != 0) {
        return fail("operands whose dims along a partition do not fit each other");
    }
    for own in operands.iter_mut().filter(|own| !own.is_value()) {
        let mut split = vec![];
        let mut inside = 1;
        for &(count, step) in own.columns.iter().rev() {
            let (first, last) = (inside, inside * count);
            let mut before = first;
            for &end in ends.iter().filter(|&&end| end > first && end <= last) {
                split.push((end / before, step * (before / first)));
                before = end;
            }
            inside = last;
        }
        split.reverse();
        own.columns = split;
    }
    Ok(())
}
