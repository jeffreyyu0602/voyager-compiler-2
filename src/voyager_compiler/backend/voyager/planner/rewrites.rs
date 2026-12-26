//! Step 1: a kernel on a private copy of its program, with its moves put where
//! the copies between DRAM and the chip can do them.
use crate::backend::voyager::program::*;
use crate::backend::voyager::refusal::Refusal;
use std::collections::{HashMap, HashSet};

/// A kernel as one way of planning it sees it.
#[derive(Clone, Debug)]
pub struct Draft {
    pub name: String,
    pub program: Program,
    /// By value: every tile reads it whole, a table or a single element.
    whole: Vec<bool>,
    pub pieces: Vec<Piece>,
    pub results: Vec<Stored>,
    /// The values whose dims are the loops, once they are chosen.
    pub anchors: Vec<ValueId>,
    names: Names,
    /// The first op made since the kernel was read, or cut at its cat.
    first_new: OpId,
}

/// An input that is a run of another input along one dim.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub value: ValueId,
    pub of: ValueId,
    pub dim: usize,
    pub start: i64,
    /// The op it stands behind in the order.
    behind: Option<OpId>,
}

/// A value the kernel stores.
#[derive(Clone, Debug)]
pub struct Stored {
    pub value: ValueId,
    /// The result of the kernel it is, or is a run of.
    pub result: usize,
    /// The run's dim, where it starts, and the shape of the whole result.
    pub part: Option<(usize, i64, Vec<i64>)>,
    /// The dim of the result each dim of the value goes to, and the shape the
    /// store gives it.
    pub order: Option<(Vec<usize>, Vec<i64>)>,
}

/// The name one of several results of an op asks for.
const PICK: &str = "getitem";

/// The names a graph has given, which it never gives again. A number behind a
/// name counts on from the last one its base got.
#[derive(Clone, Debug, Default)]
pub struct Names {
    used: HashSet<String>,
    last: HashMap<String, u64>,
}
impl Names {
    pub fn take(&mut self, asked: &str) -> String {
        let numbered = asked.rsplit_once('_').and_then(|(base, digits)| {
            let number = digits.parse().ok().filter(|_| !base.is_empty())?;
            Some((base, number))
        });
        let base = numbered.map_or(asked, |(base, _)| base);
        let mut name = asked.to_owned();
        let last = || self.last.get(base).copied().unwrap_or(0);
        let mut number = match numbered {
            Some((_, number)) if !self.used.contains(asked) => number,
            _ => last(),
        };
        while self.used.contains(&name) {
            number += 1;
            name = format!("{base}_{number}");
        }
        self.used.insert(name.clone());
        self.last.insert(base.to_owned(), number);
        name
    }
}

/// The name a new op asks for: its own and its overload's, in snake case.
pub fn name_of(target: &str) -> String {
    let own = target.split_once('.').map_or(target, |(_, own)| own);
    let mut name = String::new();
    let mut lower = false;
    for c in own.chars() {
        if c.is_ascii_uppercase() && lower {
            name.push('_');
        }
        lower = c.is_ascii_lowercase() || c.is_ascii_digit();
        name.push(if c == '.' {
            '_'
        } else {
            c.to_ascii_lowercase()
        });
    }
    name
}

impl Draft {
    pub fn new(kernel: &Kernel) -> Self {
        let program = kernel.program.clone();
        let mut names = Names::default();
        for value in &program.values {
            names.take(&value.name);
        }
        let mut whole = program.read_whole();
        for (value, whole) in whole.iter_mut().enumerate() {
            *whole &= program.maker(value).is_none();
        }
        let results = program.main().results.iter().filter_map(Arg::id);
        let stored = |(result, value)| Stored {
            value,
            result,
            part: None,
            order: None,
        };
        Self {
            name: kernel.name.clone(),
            whole,
            pieces: vec![],
            results: results.enumerate().map(stored).collect(),
            anchors: vec![],
            names,
            first_new: program.next_op(),
            program,
        }
    }

    pub fn is_whole(&self, value: ValueId) -> bool {
        self.whole.get(value).is_some_and(|&whole| whole)
    }
    pub fn returns(&self, value: ValueId) -> bool {
        self.results.iter().any(|result| result.value == value)
    }
    pub fn returned(&self, op: OpId) -> bool {
        self.program[op].results.iter().any(|&v| self.returns(v))
    }
    /// Whether a rewrite made an op, other than cutting the kernel at its cat.
    pub fn is_new(&self, op: OpId) -> bool {
        op >= self.first_new
    }
    /// These values and all they are made from.
    pub fn made_from(&self, mut values: Vec<ValueId>) -> Vec<ValueId> {
        for &op in self.program.main().order.iter().rev() {
            let op = &self.program[op];
            if op.results.iter().any(|v| values.contains(v)) {
                values.extend(op.operands());
            }
        }
        values
    }
    /// The input another read of one reads.
    pub fn first_read(&self, input: ValueId) -> ValueId {
        match self.program.values[input].source {
            Source::SecondRead(first) => first,
            _ => input,
        }
    }

    /// The input a value is a run of, if it is one.
    pub fn piece(&self, value: ValueId) -> Option<&Piece> {
        self.pieces.iter().find(|piece| piece.value == value)
    }

    /// A value a load brings: an input that is copied, or moves of one that
    /// nothing else reads.
    fn is_loaded(&self, value: ValueId) -> bool {
        self.is_moved(value, |v| self.program.readers(v).count() == 1)
    }
    /// Whether a value is an input not read whole, or moves of one that make
    /// values `taken` accepts.
    fn is_moved(&self, mut value: ValueId, taken: impl Fn(ValueId) -> bool) -> bool {
        while let Some(op) = self.program.maker(value) {
            let program = &self.program;
            let moved = program.moves_data(op) || program.is_view(op) || program.is_broadcast(op);
            if !moved || !taken(value) {
                return false;
            }
            let Some(source) = program.source(op) else {
                return false;
            };
            value = source;
        }
        !self.is_whole(value)
    }

    /// Whether an op makes a value, and not only views of an input.
    pub fn is_computed(&self, mut value: ValueId) -> bool {
        while let Some(op) = self.program.maker(value) {
            match self.program.source(op).filter(|_| self.program.is_view(op)) {
                Some(source) => value = source,
                None => return true,
            }
        }
        false
    }

    /// Adds an op with one result, typed like `like`.
    fn add<const N: usize>(
        &mut self,
        place: usize,
        kind: OpKind,
        target: &str,
        args: [(&str, Arg); N],
        shape: Vec<i64>,
        like: ValueId,
    ) -> ValueId {
        let name = self.names.take(&name_of(target));
        let value = Value {
            name: name.clone(),
            shape,
            ..self.program.values[like].clone()
        };
        let op = Op {
            kind,
            target: target.to_owned(),
            args: Args::positional(args),
            results: vec![],
            name,
            of: None,
            outlier_rate: 0.,
        };
        let op = self.program.insert(place, op, vec![value]);
        self.program[op].results[0]
    }

    pub fn permute(&mut self, place: usize, value: ValueId, order: &[usize]) -> ValueId {
        let shape = self.program.shape(value);
        let shape = order.iter().map(|&dim| shape[dim]).collect();
        let kind = OpKind::Permute {
            order: order.to_vec(),
        };
        let dims: Vec<i64> = order.iter().map(|&dim| dim as i64).collect();
        let args = [("self", Arg::Value(value)), ("dims", Arg::ints(&dims))];
        self.add(place, kind, "aten.permute.default", args, shape, value)
    }

    fn view(&mut self, place: usize, value: ValueId, shape: Vec<i64>) -> ValueId {
        let args = [("self", Arg::Value(value)), ("size", Arg::ints(&shape))];
        self.add(place, OpKind::View, "aten.view.default", args, shape, value)
    }
    fn reshape(&mut self, place: usize, value: ValueId, shape: Vec<i64>) -> ValueId {
        let args = [("self", Arg::Value(value)), ("shape", Arg::ints(&shape))];
        let target = "aten.reshape.default";
        self.add(place, OpKind::View, target, args, shape, value)
    }

    /// The elements from `start` on of a dim, `length` of them.
    fn slice(
        &mut self,
        place: usize,
        value: ValueId,
        dim: usize,
        start: i64,
        length: i64,
    ) -> ValueId {
        let mut shape = self.program.shape(value).to_vec();
        shape[dim] = length;
        let kind = OpKind::Slice {
            dim,
            start,
            step: 1,
        };
        let args = [
            ("self", Arg::Value(value)),
            ("dim", Arg::Int(dim as i64)),
            ("start", Arg::Int(start)),
            ("end", Arg::Int(start + length)),
        ];
        self.add(place, kind, "aten.slice.Tensor", args, shape, value)
    }

    /// A pad with a fill, also as an argument names it, of whose lengths `given`
    /// are written out, those of the last dim first.
    fn pad(
        &mut self,
        place: usize,
        value: ValueId,
        before: Vec<i64>,
        after: Vec<i64>,
        (fill, written): (f64, Arg),
        given: usize,
    ) -> ValueId {
        let sides = before.iter().zip(&after);
        let shape = self.program.shape(value).iter().zip(sides.clone());
        let shape = shape.map(|(n, (before, after))| n + before + after);
        let shape = shape.collect();
        let pads = sides.rev().flat_map(|(&b, &a)| [b, a]).take(given);
        let pads: Vec<i64> = pads.collect();
        let args = [
            ("self", Arg::Value(value)),
            ("pad", Arg::ints(&pads)),
            ("value", written),
        ];
        let kind = OpKind::Pad {
            before,
            after,
            fill,
        };
        let target = "aten.constant_pad_nd.default";
        self.add(place, kind, target, args, shape, value)
    }

    /// What a pad fills with, and how its argument names it.
    fn fill_of(&self, pad: OpId) -> (f64, Arg) {
        let fill = match self.program[pad].kind {
            OpKind::Pad { fill, .. } => fill,
            _ => 0.,
        };
        (fill, self.program[pad].args.get("value").clone())
    }

    /// A copy of an op, under a name like `name`, that reads `operands` in
    /// place of its own. Its results are typed like the old ones.
    fn copy(
        &mut self,
        place: usize,
        op: OpId,
        name: &str,
        operands: impl Fn(ValueId) -> ValueId,
        shape: impl Fn(&[i64]) -> Vec<i64>,
    ) -> OpId {
        let mut copy = self.program[op].clone();
        copy.args.rename(operands);
        copy.name = self.names.take(name);
        let names = self.result_names(op, &copy.name);
        let made = copy.results.iter().zip(names).map(|(&old, name)| Value {
            name,
            shape: shape(self.program.shape(old)),
            ..self.program.values[old].clone()
        });
        let made = made.collect();
        self.program.insert(place, copy, made)
    }

    /// Names for the results of a copy of `op`: an only result is named as the
    /// copy, one that nothing reads is not named.
    fn result_names(&mut self, op: OpId, copy: &str) -> Vec<String> {
        let results = &self.program[op].results;
        if results.len() == 1 {
            return vec![copy.to_owned()];
        }
        let read = |&v: &ValueId| !self.program.values[v].name.is_empty();
        let read: Vec<bool> = results.iter().map(read).collect();
        let name = |read| {
            if read {
                self.names.take(PICK)
            } else {
                String::new()
            }
        };
        read.into_iter().map(name).collect()
    }

    /// The result of `copy` that stands for `old`, a result of `op`.
    fn same_result(&self, op: OpId, old: ValueId, copy: OpId) -> ValueId {
        let results = self.program[op].results.iter();
        let mut pairs = results.zip(&self.program[copy].results);
        pairs.find(|(&v, _)| v == old).map_or(old, |(_, &new)| new)
    }

    /// A move done again on a value of another shape.
    fn redo(&mut self, place: usize, op: OpId, value: ValueId, shape: Vec<i64>) -> ValueId {
        let old = &self.program[op];
        let (kind, target) = (old.kind.clone(), old.target.clone());
        let mut args = old.args.clone();
        let from = self.program.source(op);
        args.rename(|v| if Some(v) == from { value } else { v });
        for name in ["shape", "size"] {
            args.set(name, Arg::ints(&shape));
        }
        let redone = self.add(place, kind, &target, [], shape, value);
        if let Some(op) = self.program.maker(redone) {
            self.program[op].args = args;
        }
        redone
    }

    /// Makes `value` a second time for `reader`, from second reads of the
    /// inputs it is made from.
    pub fn read_again(&mut self, value: ValueId, reader: OpId) -> Result<ValueId, Refusal> {
        let copy = self.second(value)?;
        let new = |v| if v == value { copy } else { v };
        self.program[reader].args.rename(new);
        Ok(copy)
    }

    /// `value` made a second time from second reads.
    pub fn second(&mut self, value: ValueId) -> Result<ValueId, Refusal> {
        let copy = self.make_again(value, true, &mut HashMap::new());
        copy.map_err(|op| {
            Refusal::limit(format!(
                "{}: a value made from it is read with two tile maps, and making it again would compute the matrix op twice",
                self.program[op].name
            ))
        })
    }

    /// A copy of `value` and of what it is made from, each once and right
    /// behind what it copies; the matrix op that would have to be copied.
    fn make_again(
        &mut self,
        value: ValueId,
        inputs_too: bool,
        copies: &mut HashMap<ValueId, ValueId>,
    ) -> Result<ValueId, OpId> {
        if let Some(&copy) = copies.get(&value) {
            return Ok(copy);
        }
        let copy = match self.program.maker(value) {
            None if self.is_whole(value) || !inputs_too => value,
            None => self.second_read(value),
            Some(op) => {
                if matches!(self.program[op].kind, OpKind::Gemm(_) | OpKind::Conv(_)) {
                    return Err(op);
                }
                let results = self.program[op].results.clone();
                let sibling = results.iter().find_map(|v| copies.get(v)).copied();
                let copied = match sibling.and_then(|v| self.program.maker(v)) {
                    Some(copied) => copied,
                    None => {
                        let operands: Vec<_> = self.program[op].operands().collect();
                        for operand in operands {
                            self.make_again(operand, inputs_too, copies)?;
                        }
                        let new = |v| copies.get(&v).copied().unwrap_or(v);
                        let old = &self.program[op];
                        // Only moves are copied from inputs that stay.
                        let name = if inputs_too {
                            old.name.clone()
                        } else {
                            name_of(&old.target)
                        };
                        let place = self.program.place(op) + 1;
                        self.copy(place, op, &name, new, <[i64]>::to_vec)
                    }
                };
                self.same_result(op, value, copied)
            }
        };
        copies.insert(value, copy);
        Ok(copy)
    }

    fn second_read(&mut self, input: ValueId) -> ValueId {
        let first = self.first_read(input);
        let same = |&&v: &&ValueId| self.first_read(v) == first;
        let reads = self.program.main().inputs.iter().filter(same).count();
        let mut name = format!("{}_read{reads}", self.program.values[first].name);
        while self.names.used.contains(&name) {
            name.push('_');
        }
        let value = Value {
            name: self.names.take(&name),
            source: Source::SecondRead(first),
            ..self.program.values[first].clone()
        };
        self.program.add_input(value)
    }

    /// Puts `new` in place of `old` everywhere.
    fn replace(&mut self, old: ValueId, new: ValueId) {
        for anchor in self.anchors.iter_mut().filter(|v| **v == old) {
            *anchor = new;
        }
        let readers: Vec<_> = self.program.readers(old).collect();
        for reader in readers {
            let renamed = |v| if v == old { new } else { v };
            self.program[reader].args.rename(renamed);
        }
        for result in self.results.iter_mut().filter(|r| r.value == old) {
            result.value = new;
        }
        let results = &mut self.program.main_mut().results;
        for result in results.iter_mut().filter(|r| r.id() == Some(old)) {
            *result = Arg::Value(new);
        }
    }

    /// Takes out the ops whose results nothing reads any more.
    fn remove_unread(&mut self) {
        for at in (0..self.program.main().order.len()).rev() {
            let op = self.program.main().order[at];
            let read = |&v: &ValueId| self.returns(v) || self.program.readers(v).next().is_some();
            if !self.program[op].results.iter().any(read) {
                self.program.main_mut().order.remove(at);
            }
        }
    }

    /// Quantizes a loaded value swapped, when a swap of the last two dims is
    /// all that reads its codes and its scales: the load then does the swap.
    pub fn swap_block_quantizes(&mut self) {
        for op in self.program.main().order.clone() {
            self.swap_block_quantize(op);
        }
        self.remove_unread();
    }

    fn swap_block_quantize(&mut self, op: OpId) -> Option<()> {
        let quantize = &self.program[op];
        let OpKind::BlockQuantize { blocks, .. } = &quantize.kind else {
            return None;
        };
        let input = self.program.source(op)?;
        let rank = self.program.shape(input).len();
        let rows = rank.checked_sub(2)?;
        let seeded = *quantize.args.get("seed") != Arg::None;
        if quantize.symbol() != "quantize_mx"
            || blocks.dims != [rows]
            || seeded
            || !self.is_loaded(input)
        {
            return None;
        }
        let results = quantize.results.clone();
        let swaps: Option<Vec<OpId>> = results.iter().map(|&v| self.swap_behind(v)).collect();
        let swaps = swaps?;
        let mut order: Vec<usize> = (0..rank).collect();
        order.swap(rows, rows + 1);
        let place = self.program.place(op);
        let swapped = self.permute(place, input, &order);
        let mut quantize = self.program[op].clone();
        if let OpKind::BlockQuantize { blocks, .. } = &mut quantize.kind {
            blocks.dims = vec![rows + 1];
        }
        quantize
            .args
            .rename(|v| if v == input { swapped } else { v });
        quantize.args.set("axes", Arg::ints(&[rank as i64 - 1]));
        quantize.name = self.names.take(&name_of(&quantize.target));
        let made = results.iter().map(|&old| {
            let value = self.program.values[old].clone();
            let shape = order.iter().map(|&dim| value.shape[dim]).collect();
            let name = self.names.take(PICK);
            Value {
                name,
                shape,
                ..value
            }
        });
        let made = made.collect();
        let quantize = self.program.insert(place + 1, quantize, made);
        for (i, swap) in swaps.into_iter().enumerate() {
            let old = self.program[swap].results[0];
            let mut new = self.program[quantize].results[i];
            if self.program.shape(new) != self.program.shape(old) {
                let shape = self.program.shape(old).to_vec();
                new = self.reshape(self.program.place(swap), new, shape);
            }
            self.replace(old, new);
        }
        Some(())
    }

    /// The swap of the last two dims that alone reads a value, through views
    /// that keep those dims.
    fn swap_behind(&self, value: ValueId) -> Option<OpId> {
        let shape = |v| self.program.shape(v);
        let mut value = value;
        loop {
            let mut readers = self.program.readers(value);
            let (Some(op), None) = (readers.next(), readers.next()) else {
                return None;
            };
            let result = self.program[op].results[0];
            let rows = shape(value).len().checked_sub(2)?;
            match &self.program[op].kind {
                _ if self.returns(value) || self.returns(result) => return None,
                OpKind::Permute { order } => {
                    let kept = order[..rows].iter().copied().eq(0..rows);
                    return (kept && order[rows] == rows + 1).then_some(op);
                }
                _ if self.program.is_view(op) && shape(result).ends_with(&shape(value)[rows..]) => {
                    value = result;
                }
                _ => return None,
            }
        }
    }

    /// Does the moves behind a cat of loaded pieces on each of the pieces, so
    /// that each lands in its run of the cat with one copy.
    pub fn move_before_cats(&mut self) {
        for cat in self.program.main().order.clone() {
            let OpKind::Cat { dim } = self.program[cat].kind else {
                continue;
            };
            let joined = self.program[cat].results[0];
            let readers: Vec<_> = self.program.readers(joined).collect();
            let first = |&op: &OpId| self.program.source(op) == Some(joined);
            let pieces: Vec<_> = self.program[cat].operands().collect();
            let loaded = |&v: &ValueId| self.is_loaded(v);
            if self.returns(joined) || !readers.iter().all(first) || !pieces.iter().all(loaded) {
                continue;
            }
            let mut cats = vec![cat];
            for &reader in readers.iter().skip(1) {
                cats.push(self.cat_again(cat, reader));
            }
            for (own, reader) in cats.into_iter().zip(readers) {
                self.move_before_cat(own, dim, reader);
            }
        }
        self.remove_unread();
    }

    fn read_once(&self, value: ValueId) -> bool {
        let operands = |op| self.program[op].operands();
        let reads = self.program.readers(value).flat_map(operands);
        reads.filter(|&v| v == value).count() == 1
    }

    /// A cat of its own for one more reader, of copies of the pieces' moves.
    fn cat_again(&mut self, cat: OpId, reader: OpId) -> OpId {
        let pieces: Vec<_> = self.program[cat].operands().collect();
        let mut copies = HashMap::new();
        for &piece in &pieces {
            // Only a product cannot be made again, and a move is none.
            let _ = self.make_again(piece, false, &mut copies);
        }
        let copied = pieces.iter().map(|v| copies.get(v).copied().unwrap_or(*v));
        let copied = copied.collect();
        let old = self.program[cat].results[0];
        let shape = self.program.shape(old).to_vec();
        let dim = self.program[cat].args.get("dim").int().unwrap_or(0);
        let place = self.program.place(cat) + 1;
        let own = self.cat(place, copied, dim, shape, old);
        let renamed = |v| if v == old { own } else { v };
        self.program[reader].args.rename(renamed);
        self.program.maker(own).unwrap_or(cat)
    }

    fn cat(
        &mut self,
        place: usize,
        pieces: Vec<ValueId>,
        dim: i64,
        shape: Vec<i64>,
        like: ValueId,
    ) -> ValueId {
        let front = if dim < 0 {
            dim + shape.len() as i64
        } else {
            dim
        };
        let kind = OpKind::Cat {
            dim: front as usize,
        };
        let pieces = Arg::List(pieces.into_iter().map(Arg::Value).collect());
        let args = [("tensors", pieces), ("dim", Arg::Int(dim))];
        self.add(place, kind, "aten.cat.default", args, shape, like)
    }

    fn move_before_cat(&mut self, cat: OpId, dim: usize, reader: OpId) {
        let reader = self.permute_before_view(reader).unwrap_or(reader);
        let chain: Vec<OpId> = self.chain(reader).into_iter().flat_map(|s| s.ops).collect();
        let Some(&last) = chain.last().filter(|&&op| !self.returned(op)) else {
            return;
        };
        // Where the joined dim is behind each move.
        let mut dims = vec![dim];
        for &op in &chain {
            match self.joined_dim_behind(op, dims[dims.len() - 1]) {
                Some(dim) => dims.push(dim),
                None => return,
            }
        }
        let mut pieces: Vec<_> = self.program[cat].operands().collect();
        let end = pieces.len() - 1;
        for (&op, pair) in chain.iter().zip(dims.windows(2)) {
            let (from, to) = (pair[0], pair[1]);
            for (i, piece) in pieces.iter_mut().enumerate() {
                let place = self.program.place(last);
                let mut shape = self.program.shape(self.program[op].results[0]).to_vec();
                shape[to] = self.program.shape(*piece)[from];
                *piece = match self.program[op].kind.clone() {
                    OpKind::Pad {
                        mut before,
                        mut after,
                        ..
                    } => {
                        if i > 0 {
                            before[to] = 0;
                        }
                        if i < end {
                            after[to] = 0;
                        }
                        if before.iter().chain(&after).all(|&n| n == 0) {
                            continue;
                        }
                        // The dims in front that stay were left out.
                        let given = self.program[op].args.get("pad").items().len();
                        self.pad(place, *piece, before, after, self.fill_of(op), given)
                    }
                    _ => self.redo(place, op, *piece, shape),
                };
            }
        }
        let old = self.program[last].results[0];
        let shape = self.program.shape(old).to_vec();
        let dim = dims[dims.len() - 1] as i64;
        let cat = self.cat(self.program.place(last), pieces, dim, shape, old);
        self.replace(old, cat);
    }

    /// Exchanges the views that only add or drop dims of one element with the
    /// permutes made since the kernel was read, so that these stand right
    /// behind what a load brings.
    pub fn permute_before_views(&mut self) {
        for view in self.program.main().order.clone() {
            let permute = self.only_reader(view).filter(|&op| self.is_new(op));
            if permute.is_some() && self.program.main().order.contains(&view) {
                self.permute_before_view(view);
            }
        }
        self.remove_unread();
    }

    /// Exchanges a view that only adds or drops dims of one element with the
    /// permute that alone reads it; the permute that stands first now.
    fn permute_before_view(&mut self, view: OpId) -> Option<OpId> {
        let permute = self
            .only_reader(view)
            .filter(|_| self.program.is_unit_view(view))?;
        let OpKind::Permute { order } = &self.program[permute].kind else {
            return None;
        };
        let source = self.program.source(view)?;
        let dims = |v, long: bool| -> Vec<usize> {
            let shape = self.program.shape(v);
            (0..shape.len())
                .filter(|&d| (shape[d] > 1) == long)
                .collect()
        };
        let (from, ones) = (dims(source, true), dims(source, false));
        let to = dims(self.program[view].results[0], true);
        let kept = order
            .iter()
            .filter_map(|dim| to.iter().position(|d| d == dim));
        let order: Vec<usize> = ones.into_iter().chain(kept.map(|i| from[i])).collect();
        let place = self.program.place(permute);
        let permuted = self.permute(place, source, &order);
        let old = self.program[permute].results[0];
        let shape = self.program.shape(old).to_vec();
        let viewed = self.view(place + 1, permuted, shape);
        self.replace(old, viewed);
        self.remove_unread();
        self.program.maker(permuted)
    }

    /// The dim that holds a cat's joined dim behind a move, None when the move
    /// cuts, repeats or regroups it.
    fn joined_dim_behind(&self, op: OpId, dim: usize) -> Option<usize> {
        let from = self.program.shape(self.program.source(op)?);
        let to = self.program.shape(self.program[op].results[0]);
        match &self.program[op].kind {
            OpKind::Permute { order } => order.iter().position(|&d| d == dim),
            OpKind::Slice { dim: cut, .. } => (*cut != dim).then_some(dim),
            OpKind::Pad { .. } => Some(dim),
            OpKind::Expand => {
                let behind = dim + to.len() - from.len();
                (to[behind] == from[dim]).then_some(behind)
            }
            OpKind::Repeat => None,
            _ => {
                let inside = |shape: &[i64], dim: usize| shape[dim + 1..].iter().product::<i64>();
                let same = |&d: &usize| to[d] == from[dim] && inside(to, d) == inside(from, dim);
                let mut found = (0..to.len()).filter(same);
                found.next().filter(|_| found.next().is_none())
            }
        }
    }

    /// Loads rows that are padded for a reduction once for the ops, too, that
    /// read nothing or one value per row beside them: they read the front of the
    /// padded rows. Where another op still needs the rows dense they all do,
    /// since a padded row takes more vectors.
    pub fn share_padded_rows(&mut self) {
        for pad in self.program.main().order.clone() {
            self.share_padded(pad);
        }
    }

    fn share_padded(&mut self, pad: OpId) -> Option<()> {
        let OpKind::Pad { before, after, .. } = &self.program[pad].kind else {
            return None;
        };
        let value = self.program.source(pad)?;
        let shape = self.program.shape(value);
        let (row, length) = (shape.len() - 1, *shape.last()?);
        let sides = before.iter().chain(&after[..row]);
        if length == 1 || after[row] <= 0 || sides.into_iter().any(|&n| n != 0) {
            return None;
        }
        if !self.is_moved(value, |_| true) {
            return None;
        }
        let place = self.program.place(pad) + 1;
        // A single loaded element goes with any rows.
        let per_row = |v: ValueId| {
            self.program.shape(v).last() == Some(&1)
                && (self.is_computed(v) || self.program.values[v].elements() > 1)
        };
        let by_row = |&op: &OpId| {
            let operands = || self.program[op].operands();
            self.program.place(op) >= place
                && self.elementwise(op)
                && (operands().count() == 1 || operands().any(per_row))
        };
        let readers = Vec::from_iter(self.program.readers(value).filter(by_row));
        if readers.is_empty() || self.is_read_dense(value, &readers) {
            return None;
        }
        let padded = self.program[pad].results[0];
        let front = self.slice(place, padded, row, 0, length);
        for reader in readers {
            let new = |v| if v == value { front } else { v };
            self.program[reader].args.rename(new);
        }
        Some(())
    }

    /// Whether an op but these reads the input that `value` views, not padded.
    fn is_read_dense(&self, value: ValueId, but: &[OpId]) -> bool {
        let mut input = value;
        while let Some(view) = self
            .program
            .maker(input)
            .filter(|&op| self.program.is_view(op))
        {
            let Some(source) = self.program.source(view) else {
                break;
            };
            input = source;
        }
        let mut views = vec![input];
        while let Some(view) = views.pop() {
            for op in self.program.readers(view) {
                match self.program[op].kind {
                    OpKind::Pad { .. } => {}
                    _ if self.program.is_view(op) => views.push(self.program[op].results[0]),
                    _ if but.contains(&op) => {}
                    _ => return true,
                }
            }
        }
        false
    }

    /// Gives an op on the front of computed rows a padded load of its own of the
    /// inputs that others read in other rows: it finds each row at the start of
    /// a vector, and they find the rows one behind the other.
    pub fn load_fronts_apart(&mut self, lanes: i64) {
        for op in self.program.main().order.clone() {
            let row = self.row(self.program[op].results[0]);
            let operands: Vec<ValueId> = self.program[op].operands().collect();
            let on_front = operands.iter().any(|&v| self.is_front(v));
            if row % lanes == 0 || !on_front || !self.elementwise(op) {
                continue;
            }
            for value in operands {
                if self.row(value) != row || !self.is_read_in_other_rows(value, op) {
                    continue;
                }
                let last = self.program.shape(value).len() - 1;
                let (before, mut after) = (vec![0; last + 1], vec![0; last + 1]);
                after[last] = lanes - row % lanes;
                let place = self.program.place(op);
                let zero = (0., Arg::Float(0.));
                let padded = self.pad(place, value, before, after, zero, 2);
                let front = self.slice(place + 1, padded, last, 0, row);
                let new = |v| if v == value { front } else { v };
                self.program[op].args.rename(new);
            }
        }
    }

    /// Whether an input that `reader` takes as `value`, itself or a view of it,
    /// has a reader that sees other rows.
    fn is_read_in_other_rows(&self, value: ValueId, reader: OpId) -> bool {
        let (mut input, mut through) = (value, reader);
        while let Some(view) = self.program.maker(input) {
            match self.program.source(view) {
                Some(source) if self.program.is_view(view) => (input, through) = (source, view),
                _ => return false,
            }
        }
        let sees = |op: OpId| match self.program.is_view(op) {
            true => self.row(self.program[op].results[0]),
            false => self.row(input),
        };
        let mut others = self.program.readers(input).filter(|&op| op != through);
        !self.is_whole(input) && others.any(|op| sees(op) != self.row(value))
    }

    fn row(&self, value: ValueId) -> i64 {
        self.program.shape(value).last().copied().unwrap_or(1)
    }

    /// Whether a value is the front of the rows of one that an op computes.
    fn is_front(&self, value: ValueId) -> bool {
        let Some(op) = self.program.maker(value) else {
            return false;
        };
        let OpKind::Slice {
            dim,
            start: 0,
            step: 1,
        } = self.program[op].kind
        else {
            return false;
        };
        let source = self.program.source(op);
        dim + 1 == self.program.shape(value).len() && source.is_some_and(|v| self.is_computed(v))
    }

    /// Gives a pad of a viewed input that other ops read too views of its own,
    /// so that one load views and pads.
    pub fn pad_own_views(&mut self) {
        for pad in self.program.main().order.clone() {
            let padded = matches!(self.program[pad].kind, OpKind::Pad { .. });
            let Some(value) = self.program.source(pad).filter(|_| padded) else {
                continue;
            };
            let view = self.program.maker(value);
            if view.is_none_or(|op| !self.program.is_view(op))
                || self.read_once(value) && !self.returns(value)
                || !self.is_moved(value, |_| true)
            {
                continue;
            }
            // Only a product cannot be made again, and a view is none.
            if let Ok(own) = self.make_again(value, false, &mut HashMap::new()) {
                let new = |v| if v == value { own } else { v };
                self.program[pad].args.rename(new);
            }
        }
    }

    /// Moves a pad in front of the views and permutes between it and a loaded
    /// value, so that one load pads and the views regroup the padded tile.
    pub fn pad_before_views(&mut self) {
        for pad in self.program.main().order.clone() {
            self.pad_before(pad);
        }
        self.remove_unread();
    }

    fn pad_before(&mut self, pad: OpId) -> Option<()> {
        let OpKind::Pad { before, after, .. } = self.program[pad].kind.clone() else {
            return None;
        };
        if self.returned(pad) || before.iter().chain(&after).any(|&n| n < 0) {
            return None;
        }
        // From the pad back to the value under the views and permutes.
        let mut passed = vec![];
        let mut value = self.program.source(pad)?;
        while let Some(op) = self.program.maker(value) {
            let source = self.program.source(op)?;
            let under = self.program.maker(source);
            let repeated = under.is_some_and(|op| self.program.is_broadcast(op));
            let permute = matches!(self.program[op].kind, OpKind::Permute { .. });
            let taken = permute || self.program.is_view(op) && !repeated;
            if !taken || self.returns(value) || !self.read_once(value) {
                break;
            }
            passed.push(op);
            value = source;
        }
        let &first = passed.last()?;
        if !self.is_moved(value, |_| true) {
            return None;
        }
        // Where the padded dims stand, from the pad back to that value.
        let sides = before.into_iter().zip(after).enumerate();
        let padded = sides.filter(|&(_, side)| side != (0, 0));
        let mut dims = vec![Vec::from_iter(padded)];
        for &op in &passed {
            let ahead = dims[dims.len() - 1].iter();
            let ahead = ahead.map(|&(dim, side)| Some((self.dim_ahead(op, dim)?, side)));
            dims.push(ahead.collect::<Option<_>>()?);
        }
        let rank = self.program.shape(value).len();
        let (mut before, mut after) = (vec![0; rank], vec![0; rank]);
        for (dim, side) in dims.pop()? {
            (before[dim], after[dim]) = side;
        }
        let place = self.program.place(first);
        let fill = self.fill_of(pad);
        let mut padded = self.pad(place, value, before, after, fill, 2 * rank);
        for (&op, dims) in passed.iter().zip(&dims).rev() {
            let mut shape = self.program.shape(self.program[op].results[0]).to_vec();
            for &(dim, (before, after)) in dims {
                shape[dim] += before + after;
            }
            padded = self.redo(self.program.place(passed[0]), op, padded, shape);
        }
        self.replace(self.program[pad].results[0], padded);
        Some(())
    }

    /// The dim of a view's or permute's source that one dim of its result is.
    fn dim_ahead(&self, op: OpId, dim: usize) -> Option<usize> {
        if let OpKind::Permute { order } = &self.program[op].kind {
            return Some(order[dim]);
        }
        let from = self.program.shape(self.program.source(op)?);
        let to = self.program.shape(self.program[op].results[0]);
        let ahead = |shape: &[i64], dim: usize| shape[..dim].iter().product::<i64>();
        (0..from.len()).find(|&d| from[d] == to[dim] && ahead(from, d) == ahead(to, dim))
    }

    /// Reads a piece of an input as a slice of the whole one where the kernel
    /// loads both through the same permutes.
    pub fn slice_shared_inputs(&mut self) {
        for piece in self.pieces.clone() {
            if self.slice_shared_input(piece).is_some() {
                self.remove_unread();
                self.pieces.retain(|other| other.value != piece.value);
                self.program
                    .main_mut()
                    .inputs
                    .retain(|&input| input != piece.value);
            }
        }
    }

    fn slice_shared_input(&mut self, piece: Piece) -> Option<()> {
        let (mut part, mut whole, mut dim) = (piece.value, piece.of, piece.dim);
        let unlike = self
            .program
            .shape(part)
            .iter()
            .zip(self.program.shape(whole));
        if unlike.filter(|(a, b)| a != b).count() != 1 {
            return None;
        }
        let mut permuted = false;
        while let Some(op) = self
            .program
            .readers(part)
            .next()
            .filter(|_| self.read_once(part))
        {
            let permute = match &self.program[op].kind {
                OpKind::Permute { order } => Some(order.iter().position(|&d| d == dim)?),
                _ if permuted && self.elementwise(op) => None,
                _ => break,
            };
            let mut args = self.program[op].args.clone();
            args.rename(|v| if v == part { whole } else { v });
            let same = |&other: &OpId| {
                self.program[other].target == self.program[op].target
                    && self.program[other].args == args
            };
            let Some(same) = self.program.readers(whole).find(same) else {
                break;
            };
            (part, whole) = (self.program[op].results[0], self.program[same].results[0]);
            dim = permute.unwrap_or(dim);
            permuted |= permute.is_some();
        }
        let place = self.program.place(self.program.readers(part).next()?);
        let made = self.program.place(self.program.maker(whole)?);
        if !permuted || made >= place {
            return None;
        }
        let length = self.program.shape(part)[dim];
        let slice = self.slice(place, whole, dim, piece.start, length);
        self.replace(part, slice);
        Some(())
    }

    /// Each element of its result depends on one element of each operand.
    pub fn elementwise(&self, op: OpId) -> bool {
        let float = |v: ValueId| self.program.values[v].computed_as.is_float();
        let cast = self.program[op].kind == OpKind::Cast;
        self.program[op].kind.elementwise()
            || cast && self.program[op].operands().all(float) && float(self.program[op].results[0])
    }

    /// Moves permutes behind the elementwise ops and slices that read them, up
    /// to the results, whose stores can then take them.
    pub fn permute_results(&mut self) {
        let mut orders: Vec<(Vec<usize>, Vec<OpId>)> = vec![];
        for &op in &self.program.main().order {
            let OpKind::Permute { order } = &self.program[op].kind else {
                continue;
            };
            match orders.iter_mut().find(|(same, _)| same == order) {
                Some((_, group)) => group.push(op),
                None => orders.push((order.clone(), vec![op])),
            }
        }
        for (order, group) in orders {
            if self.permute_behind(&order, &group).is_none() && group.len() > 1 {
                for permute in group {
                    self.permute_behind(&order, &[permute]);
                }
            }
        }
        self.remove_unread();
    }

    fn permute_behind(&mut self, order: &[usize], permutes: &[OpId]) -> Option<()> {
        let program = &self.program;
        let sources = permutes.iter().map(|&op| program.source(op));
        let sources = sources.collect::<Option<Vec<_>>>()?;
        let loaded = |&source: &ValueId| self.is_loaded(source);
        if permutes.iter().any(|&op| self.returned(op)) || sources.iter().any(loaded) {
            return None;
        }
        // Every op the permuted values reach, and the inputs beside them.
        let mut permuted: Vec<ValueId> = vec![];
        permuted.extend(permutes.iter().map(|&op| program[op].results[0]));
        let mut cone = vec![];
        let mut inputs = vec![];
        for &op in &program.main().order {
            if !program[op].operands().any(|v| permuted.contains(&v)) {
                continue;
            }
            let sliced = matches!(program[op].kind, OpKind::Slice { .. });
            if !sliced && !self.elementwise(op) {
                return None;
            }
            for beside in program[op].operands().filter(|v| !permuted.contains(v)) {
                if program.values[beside].elements() == 1 {
                    continue;
                }
                let input = program.maker(beside).is_none() && !self.is_whole(beside);
                let ranked = program.shape(beside).len() == order.len();
                if !input || !ranked || !program[op].target.starts_with("aten.") {
                    return None;
                }
                if !inputs.contains(&beside) {
                    inputs.push(beside);
                }
            }
            permuted.extend(&program[op].results);
            cone.push(op);
        }
        if !cone.iter().any(|&op| self.returned(op)) {
            return None;
        }
        let mut back = vec![0; order.len()];
        order
            .iter()
            .enumerate()
            .for_each(|(to, &from)| back[from] = to);
        let mut new: HashMap<ValueId, ValueId> = HashMap::new();
        for (&op, source) in permutes.iter().zip(sources) {
            new.insert(self.program[op].results[0], source);
        }
        for input in inputs {
            let pieces = self.pieces.iter().find(|piece| piece.value == input);
            let behind = pieces.and_then(|piece| piece.behind);
            let behind = behind.map_or(0, |op| self.program.place(op) + 1);
            let place = self.program.place(cone[0]).max(behind);
            let shape = self.program.shape(input);
            let moved = if reorders(&back, shape) {
                self.permute(place, input, &back)
            } else {
                let shape = back.iter().map(|&dim| shape[dim]).collect();
                self.view(place, input, shape)
            };
            new.insert(input, moved);
        }
        for op in cone {
            let Op { args, kind, .. } = &mut self.program[op];
            args.rename(|v| new.get(&v).copied().unwrap_or(v));
            if let OpKind::Slice { dim, .. } = kind {
                *dim = order[*dim];
                args.set("dim", Arg::Int(*dim as i64));
            }
            let value = self.program[op].results[0];
            let shape = self.program.shape(value);
            self.program.values[value].shape = back.iter().map(|&dim| shape[dim]).collect();
            for at in 0..self.results.len() {
                if self.results[at].value == value {
                    let place = self.program.place(op) + 1;
                    self.results[at].value = self.permute(place, value, order);
                }
            }
        }
        Some(())
    }

    /// Permutes the operand of each reduction that folds the lanes of a vector
    /// and other dims with a kept one between them, so that all it folds lies
    /// behind what it keeps: the reducer folds only vectors that follow each
    /// other, and the accumulator never folds lanes.
    pub fn gather_reduced_dims(&mut self) {
        for op in self.program.main().order.clone() {
            self.gather_reduced(op);
        }
    }

    fn gather_reduced(&mut self, op: OpId) -> Option<()> {
        let OpKind::Reduce { how, dims, keep } = self.program[op].kind.clone() else {
            return None;
        };
        let source = self.program.source(op)?;
        let shape = self.program.shape(source);
        let (rank, count) = (shape.len(), dims.len());
        let lanes = shape.iter().rposition(|&n| n > 1)?;
        let trailing = dims.iter().copied().eq(rank - count..rank);
        if how == Reduction::Other || trailing || !dims.contains(&lanes) {
            return None;
        }
        let kept = (0..rank).filter(|dim| !dims.contains(dim));
        let order: Vec<usize> = kept.chain(dims.iter().copied()).collect();
        let place = self.program.place(op);
        let gathered = self.permute(place, source, &order);
        let last: Vec<i64> = (rank - count..rank).map(|dim| dim as i64).collect();
        let reduce = &mut self.program[op];
        reduce
            .args
            .rename(|v| if v == source { gathered } else { v });
        reduce.args.set("dim", Arg::ints(&last));
        reduce.args.set("keepdim", Arg::Bool(false));
        reduce.kind = OpKind::Reduce {
            how,
            dims: (rank - count..rank).collect(),
            keep: false,
        };
        let result = reduce.results[0];
        if keep {
            let shape = self.program.shape(result).to_vec();
            let folded = order[..rank - count].iter().map(|&dim| shape[dim]);
            self.program.values[result].shape = folded.collect();
            let viewed = self.view(place + 2, result, shape);
            self.replace(result, viewed);
            // `replace` names the view in its own operand too.
            let view = self.program.maker(viewed)?;
            self.program[view].args.set("self", Arg::Value(result));
        }
        Some(())
    }

    /// `value`, which `reader` reads, with its last two dims swapped: ahead of
    /// the elementwise ops that make it for this reader alone, so that the
    /// loads of what they read do the swap.
    pub fn swapped(&mut self, value: ValueId, reader: OpId) -> ValueId {
        let rank = self.program.shape(value).len();
        if let Some(maker) = self.swaps_ahead(value, Some(reader)) {
            for operand in self.program[maker].operands().collect::<Vec<_>>() {
                if !self.is_constant(operand) {
                    let swapped = self.swapped(operand, maker);
                    let new = |v| if v == operand { swapped } else { v };
                    self.program[maker].args.rename(new);
                }
            }
            self.program.values[value].shape.swap(rank - 2, rank - 1);
            return value;
        }
        let maker = self.program.maker(value);
        let place = maker.map_or(0, |op| self.program.place(op) + 1);
        let mut order: Vec<usize> = (0..rank).collect();
        order.swap(rank - 2, rank - 1);
        if let Some(OpKind::Permute { order: first }) = maker.map(|op| &self.program[op].kind) {
            let both: Vec<usize> = order.iter().map(|&dim| first[dim]).collect();
            if let Some(source) = maker.and_then(|op| self.program.source(op)) {
                return match both.is_sorted() {
                    true => source,
                    false => self.permute(place, source, &both),
                };
            }
        }
        self.permute(place, value, &order)
    }
    /// The elementwise op that makes `value` for `reader` alone, if a swap
    /// passes it: at most one of its operands is no load's, which a pass then
    /// reads swapped.
    fn swaps_ahead(&self, value: ValueId, reader: Option<OpId>) -> Option<OpId> {
        let maker = self.program.maker(value)?;
        let op = &self.program[maker];
        let rank = self.program.shape(value).len();
        let alone = self.program.readers(value).all(|op| Some(op) == reader);
        if !alone || self.returns(value) || !self.elementwise(maker) || op.results.len() > 1 {
            return None;
        }
        let moving = || op.operands().filter(|&v| !self.is_constant(v));
        let ranked = moving().all(|v| self.program.shape(v).len() == rank);
        let computed = moving().filter(|&v| !self.swaps_in_loads(v, maker));
        (ranked && computed.count() < 2).then_some(maker)
    }
    /// Whether loads alone can bring a value swapped.
    fn swaps_in_loads(&self, value: ValueId, reader: OpId) -> bool {
        self.is_moved(value, |_| true)
            || self.swaps_ahead(value, Some(reader)).is_some_and(|maker| {
                let mut operands = self.program[maker].operands();
                operands.all(|v| self.is_constant(v) || self.swaps_in_loads(v, maker))
            })
    }
    /// Whether every tile reads the same of a value: a table or one element.
    fn is_constant(&self, value: ValueId) -> bool {
        self.is_whole(value) || self.program.values[value].elements() == 1
    }

    /// Gives the permutes in front of a result to its store.
    pub fn store_permutes(&mut self) {
        for at in 0..self.results.len() {
            self.store_permute(at);
        }
        self.remove_unread();
    }

    fn store_permute(&mut self, at: usize) -> Option<()> {
        let old = self.results[at].value;
        let shape = self.program.shape(old).to_vec();
        let mut order: Vec<usize> = (0..shape.len()).collect();
        let mut value = old;
        let mut reader = None;
        while let Some(op) = self.program.maker(value) {
            let OpKind::Permute { order: permute } = &self.program[op].kind else {
                break;
            };
            let returned = self.results.iter().filter(|r| r.value == value).count();
            let alone = self.program.readers(value).all(|op| Some(op) == reader);
            if !alone || returned != usize::from(value == old) {
                break;
            }
            order = order.iter().map(|&dim| permute[dim]).collect();
            value = self.program.source(op)?;
            reader = Some(op);
        }
        let mut under = value;
        while let Some(op) = self
            .program
            .maker(under)
            .filter(|&op| self.program.is_view(op))
        {
            under = self.program.source(op)?;
        }
        let taken = self.join_slices(under);
        let last = reader.filter(|_| taken)?;
        // `join_slices` may have made another op of what is under the chain.
        value = self.program.source(last)?;
        if self.returns(value) {
            let shape = self.program.shape(value).to_vec();
            let behind = self.program.maker(value);
            let place = behind.map_or(0, |op| self.program.place(op) + 1);
            value = self.view(place, value, shape);
        }
        let mut to = vec![0; order.len()];
        order.iter().enumerate().for_each(|(i, &dim)| to[dim] = i);
        self.results[at].value = value;
        self.results[at].order = Some((to, shape));
        Some(())
    }

    /// Makes one slice of slices of a slice along one dim. Whether a store can
    /// read the value under a permute: no input, stepped slice, or slice of
    /// something no pass computes.
    fn join_slices(&mut self, mut value: ValueId) -> bool {
        let slice = |program: &Program, value| {
            let op = program.maker(value)?;
            match program[op].kind {
                OpKind::Slice { dim, start, step } => Some((op, dim, start, step)),
                _ => None,
            }
        };
        let inner = slice(&self.program, value);
        let source = inner.and_then(|(op, ..)| self.program.source(op));
        let outer = source.and_then(|source| slice(&self.program, source));
        if let (Some((op, dim, start, 1)), Some((outer, same, offset, 1))) = (inner, outer) {
            if let Some(source) = self.program.source(outer).filter(|_| same == dim) {
                let length = self.program.shape(value)[dim];
                let place = self.program.place(op);
                let joined = self.slice(place, source, dim, offset + start, length);
                self.replace(value, joined);
                value = joined;
            }
        }
        match slice(&self.program, value) {
            Some((op, .., step)) => {
                let source = self.program.source(op);
                let made = source.is_some_and(|source| self.program.maker(source).is_some());
                let again = source.and_then(|source| slice(&self.program, source));
                step == 1 && made && again.is_none()
            }
            None => self.program.maker(value).is_some(),
        }
    }

    pub fn cats(&self) -> usize {
        let cat = |&&op: &&OpId| matches!(self.program[op].kind, OpKind::Cat { .. });
        self.program.main().order.iter().filter(cat).count()
    }

    /// The kernel with each result behind its one cat computed and stored
    /// piece by piece. None when an op does not work piece by piece.
    pub fn cut_at_cat(&self) -> Result<Option<Self>, Refusal> {
        let cat = self
            .program
            .main()
            .order
            .iter()
            .find_map(|&op| match self.program[op].kind {
                OpKind::Cat { dim } => Some((op, dim)),
                _ => None,
            });
        let Some((cat, dim)) = cat else {
            return Ok(None);
        };
        let Some(cutter) = Cutter::new(self, cat, dim) else {
            return Ok(None);
        };
        cutter.cut()
    }
}

/// Copies a kernel into a new one, in which values are cut into the pieces of
/// its cat. Dims are counted from the last.
struct Cutter<'a> {
    old: &'a Draft,
    new: Draft,
    joined: ValueId,
    /// Counted from the last dim, 1 for that one.
    depth: usize,
    length: i64,
    /// The pieces of the cat, with their starts and lengths.
    pieces: Vec<(ValueId, i64, i64)>,
    reached: HashSet<ValueId>,
    whole: HashSet<ValueId>,
    /// By value and piece.
    parts: HashMap<(ValueId, usize), ValueId>,
}

impl<'a> Cutter<'a> {
    fn new(old: &'a Draft, cat: OpId, dim: usize) -> Option<Self> {
        let program = &old.program;
        let joined = program[cat].results[0];
        let mut start = 0;
        let pieces = program[cat].operands().map(|piece| {
            let length = program.shape(piece)[dim];
            start += length;
            (piece, start - length, length)
        });
        let mut new = Draft {
            names: Names::default(),
            pieces: vec![],
            results: vec![],
            ..old.clone()
        };
        new.program.main_mut().order.clear();
        for &input in &program.main().inputs {
            new.names.take(&program.values[input].name);
        }
        let mut cutter = Self {
            old,
            new,
            joined,
            depth: program.shape(joined).len() - dim,
            length: program.shape(joined)[dim],
            pieces: pieces.collect(),
            reached: HashSet::from([joined]),
            whole: HashSet::new(),
            parts: HashMap::new(),
        };
        for &op in &program.main().order {
            if program[op].operands().any(|v| cutter.reached.contains(&v)) {
                if !cutter.works_by_piece(op) {
                    return None;
                }
                cutter.reached.extend(&program[op].results);
            }
        }
        Some(cutter)
    }

    fn works_by_piece(&self, op: OpId) -> bool {
        match &self.old.program[op].kind {
            OpKind::Cast | OpKind::BlockQuantize { .. } => true,
            OpKind::Permute { order } => {
                let dim = order.len().checked_sub(self.depth);
                dim.is_some_and(|dim| order[dim] == dim)
            }
            kind => kind.elementwise(),
        }
    }

    fn cut(mut self) -> Result<Option<Draft>, Refusal> {
        for result in &self.old.results {
            if !self.reached.contains(&result.value) {
                let value = self.copy_whole(result.value);
                self.new.results.push(Stored {
                    value,
                    ..result.clone()
                });
            }
        }
        for j in 0..self.pieces.len() {
            for result in &self.old.results {
                if !self.reached.contains(&result.value) || self.pieces[j].2 == 0 {
                    continue;
                }
                let Some(mut value) = self.part(result.value, j) else {
                    return Ok(None);
                };
                if self.new.program.maker(value).is_none() {
                    return Ok(None);
                }
                if self.new.returns(value) {
                    let shape = self.new.program.shape(value).to_vec();
                    let end = self.new.program.main().order.len();
                    value = self.new.view(end, value, shape);
                }
                let shape = self.old.program.shape(result.value).to_vec();
                let dim = shape.len() - self.depth;
                let start = self.pieces[j].1 * shape[dim] / self.length;
                self.new.results.push(Stored {
                    value,
                    part: Some((dim, start, shape)),
                    ..result.clone()
                });
            }
        }
        for &anchor in &self.old.anchors {
            let part = |j| self.parts.get(&(anchor, j)).copied();
            let parts = (0..self.pieces.len()).filter_map(part);
            self.new.anchors = match self.whole.contains(&anchor) {
                true => vec![anchor],
                false => parts.collect(),
            };
            if self.new.anchors.is_empty() {
                return Err(Refusal::unbuilt(format!(
                    "{}: cut at its cat, the kernel holds neither its anchor {} nor a piece of it",
                    self.old.name, self.old.program.values[anchor].name
                )));
            }
        }
        self.new.first_new = self.new.program.next_op();
        Ok(Some(self.new))
    }

    /// The operands of an op in the order they are made: the first one last.
    fn operands(&self, op: OpId) -> Vec<ValueId> {
        let mut operands: Vec<_> = self.old.program[op].operands().collect();
        if !operands.is_empty() {
            operands.rotate_left(1);
        }
        operands
    }

    /// Keeps a value, and the op that makes it, as they are.
    fn copy_whole(&mut self, value: ValueId) -> ValueId {
        if !self.whole.insert(value) {
            return value;
        }
        let Some(op) = self.old.program.maker(value) else {
            return value;
        };
        let results = &self.old.program[op].results;
        if !results
            .iter()
            .any(|v| *v != value && self.whole.contains(v))
        {
            for operand in self.operands(op) {
                self.copy_whole(operand);
            }
            let name = self.new.names.take(&self.old.program[op].name);
            let names = self.new.result_names(op, &name);
            for (&result, name) in results.iter().zip(names) {
                self.new.program.values[result].name = name;
            }
            self.new.program[op].name = name;
            self.new.program.main_mut().order.push(op);
        }
        value
    }

    /// The dim of a value that the cat's pieces cut, if it has it.
    fn cut_dim(&self, value: ValueId) -> Option<usize> {
        let shape = self.old.program.shape(value);
        let dim = shape.len().checked_sub(self.depth)?;
        (shape[dim] > 1).then_some(dim)
    }

    /// Part `j` of a value. None when the value has elements that stand for
    /// more than one piece.
    fn part(&mut self, value: ValueId, j: usize) -> Option<ValueId> {
        if let Some(&part) = self.parts.get(&(value, j)) {
            return Some(part);
        }
        let (piece, start, length) = self.pieces[j];
        let program = &self.old.program;
        let maker = program.maker(value);
        let results = maker.map_or(vec![value], |op| program[op].results.clone());
        let cut = results.iter().any(|&v| self.cut_dim(v).is_some());
        let part = if value == self.joined {
            self.copy_whole(piece)
        } else if self.old.is_whole(value) || !cut {
            self.copy_whole(value)
        } else {
            for &result in &results {
                let shape = program.shape(result);
                if let Some(dim) = shape.len().checked_sub(self.depth) {
                    // One element of a scale stands for a block of the cat.
                    let size = shape[dim];
                    let block = self.length / size;
                    if self.length % size != 0 || start % block != 0 || length % block != 0 {
                        return None;
                    }
                }
            }
            match maker {
                Some(op) if self.works_by_piece(op) => self.op_part(op, value, j)?,
                Some(_) => self.slice_part(value, j)?,
                None if self.sliced(value) => self.slice_part(value, j)?,
                None => self.input_part(value, j)?,
            }
        };
        self.parts.insert((value, j), part);
        Some(part)
    }

    /// Whether some slice of the kernel reads an input.
    fn sliced(&self, input: ValueId) -> bool {
        let program = &self.old.program;
        let slice = |op| matches!(program[op].kind, OpKind::Slice { .. });
        program.readers(input).any(slice)
    }

    /// Its start and length along the cut dim of a value.
    fn run(&self, value: ValueId, dim: usize, j: usize) -> (i64, i64) {
        let block = self.length / self.old.program.shape(value)[dim];
        let (_, start, length) = self.pieces[j];
        (start / block, length / block)
    }

    fn slice_part(&mut self, value: ValueId, j: usize) -> Option<ValueId> {
        let dim = self.cut_dim(value)?;
        let (start, length) = self.run(value, dim, j);
        let whole = self.copy_whole(value);
        let end = self.new.program.main().order.len();
        Some(self.new.slice(end, whole, dim, start, length))
    }

    fn input_part(&mut self, value: ValueId, j: usize) -> Option<ValueId> {
        let dim = self.cut_dim(value)?;
        let (start, length) = self.run(value, dim, j);
        let input = &self.old.program.values[value];
        let mut name = format!("{}_{j}", input.name);
        while self.new.names.used.contains(&name) {
            name.push('_');
        }
        let mut part = Value {
            name: self.new.names.take(&name),
            source: Source::Run {
                of: value,
                dim,
                start,
            },
            ..input.clone()
        };
        part.shape[dim] = length;
        let part = self.new.program.add_input(part);
        self.new.pieces.push(Piece {
            value: part,
            of: value,
            dim,
            start,
            behind: self.new.program.main().order.last().copied(),
        });
        Some(part)
    }

    fn op_part(&mut self, op: OpId, value: ValueId, j: usize) -> Option<ValueId> {
        let results = &self.old.program[op].results;
        let sibling = results.iter().find_map(|&v| self.parts.get(&(v, j)));
        let copy = match sibling.and_then(|&v| self.new.program.maker(v)) {
            Some(copy) => copy,
            None => {
                let mut parts = HashMap::new();
                for operand in self.operands(op) {
                    parts.insert(operand, self.part(operand, j)?);
                }
                let end = self.new.program.main().order.len();
                let new = |v| parts.get(&v).copied().unwrap_or(v);
                let (length, depth, piece) = (self.length, self.depth, self.pieces[j].2);
                let shape = |old: &[i64]| {
                    let mut shape = old.to_vec();
                    if let Some(dim) = old.len().checked_sub(depth).filter(|&dim| old[dim] > 1) {
                        shape[dim] = piece * old[dim] / length;
                    }
                    shape
                };
                let name = &self.old.program[op].name;
                self.new.copy(end, op, name, new, shape)
            }
        };
        Some(self.new.same_result(op, value, copy))
    }
}
