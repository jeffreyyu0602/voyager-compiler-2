//! One kernel: its loops, conditions, numbers and tiles.
use super::access::{ap, Dim, Sum, Tile};
use super::copies::number;
use super::steps::accesses;

use crate::backend::trainium::dialect::{targets, COLUMNS, COPIES, PARTITIONS, PSUM};
use crate::backend::trainium::hardware::Hardware;
use crate::codegen::ir::module::{
    fail, Arg, Contents, Dtype, Error, Module, OpId, Operation, RegionId, Result, Source, Space,
    Type, ValueId,
};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::{is_view, layout_of};
use crate::codegen::plan::ceil;
use std::collections::{HashMap, HashSet};

/// A buffer of the kernel.
#[derive(Clone)]
struct Buffer {
    name: String,
    slots: i64,
    /// How the partitions hold it; None in DRAM.
    held: Option<Tile>,
}

/// A buffer or a part of one.
pub struct Place {
    pub buffer: ValueId,
    /// Its variable, with the slot.
    pub name: String,
    /// The first element, in the order of the buffer.
    pub offset: Sum,
    pub dims: Vec<Dim>,
}

/// An NKI kernel: its text, and the tensors that it reads and those that it makes and gives.
pub struct Function {
    /// Made of the text, so that equal kernels have one.
    pub name: String,
    pub text: String,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    /// Those that are positions of a `topk`.
    pub positions: HashSet<ValueId>,
}

pub struct Kernel<'a> {
    pub module: &'a Module,
    pub hardware: &'a Hardware,
    /// The engine that is named for a number on a tile; None leaves it to neuronx-cc.
    pub engine: Option<&'static str>,
    lines: Vec<String>,
    /// By variable, the rows and the columns of a tile as it is declared.
    declared: HashMap<String, (i64, i64)>,
    /// The first instruction that reaches outside a tile.
    stray: Option<String>,
    depth: usize,
    count: usize,
    buffers: HashMap<ValueId, Buffer>,
    /// The tensors that it makes, as the kernel at hand writes them.
    made: HashMap<ValueId, Buffer>,
    numbers: HashMap<ValueId, String>,
    /// Those of them that only the chip knows.
    on_chip: HashSet<ValueId>,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
    /// The tiles of the kernel at hand that get the positions of a `topk`.
    positions: HashSet<ValueId>,
}

/// Kernels as one function: each reads what those before it have made.
pub fn write(module: &Module, kernels: &[OpId], hardware: &Hardware) -> Result<Function> {
    let mut own = Kernel {
        module,
        hardware,
        engine: None,
        lines: vec![],
        declared: HashMap::new(),
        stray: None,
        depth: 1,
        count: 0,
        buffers: HashMap::new(),
        made: HashMap::new(),
        numbers: HashMap::new(),
        on_chip: HashSet::new(),
        inputs: vec![],
        outputs: vec![],
        positions: HashSet::new(),
    };
    let written = own.find_tensors(kernels)?;
    let mut positions = HashSet::new();
    for (&kernel, written) in kernels.iter().zip(written) {
        own.positions = positions_of(module, kernel)?;
        for op in module.walk(module[kernel].regions[0]) {
            let op = &module[op];
            if op.target == ops::ASYNC_STORE
                && own.positions.contains(&module.buffer(op.arg("src")?))
            {
                positions.insert(module.buffer(op.arg("dst")?));
            }
        }
        let written_by = |why: Error| why.of_kernel(&module[kernel].name);
        own.region(module[kernel].regions[0], &[])
            .map_err(&written_by)?;
        if let Some(why) = own.stray.take() {
            return fail(why).map_err(written_by);
        }
        for value in written {
            own.buffers.insert(value, own.made[&value].clone());
        }
    }
    let given = own.outputs.iter().map(|value| &*own.made[value].name);
    let given = given.collect::<Vec<_>>().join(", ");
    own.line(format!("return {given}"));
    let Kernel {
        lines,
        inputs,
        outputs,
        ..
    } = own;
    let names = (0..inputs.len()).map(|nth| format!("in{nth}"));
    let names = names.collect::<Vec<_>>().join(", ");
    let body = lines.join("\n");
    let name = format!("kernel_{:012x}", digest(&format!("({names})\n{body}")));
    Ok(Function {
        text: format!("@nki.jit\ndef {name}({names}):\n{body}\n"),
        name,
        inputs,
        outputs,
        positions,
    })
}

/// FNV-1a, in 48 bits.
fn digest(text: &str) -> u64 {
    let hash = text.bytes().fold(0xcbf29ce484222325u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
    hash >> 16
}

/// The dtype by NKI's name: an int64 is an int32 here, a bool a byte.
pub fn dtype(dtype: &Dtype) -> Result<&'static str> {
    Ok(match &*dtype.0 {
        "bfloat16" => "nl.bfloat16",
        "float16" => "nl.float16",
        "float32" => "nl.float32",
        "fp8_e4m3_ieee" => "nl.float8_e4m3",
        "int64" | "int32" => "nl.int32",
        "uint32" => "nl.uint32",
        "int16" => "nl.int16",
        "int8" => "nl.int8",
        "uint8" | "bool" => "nl.uint8",
        other => return fail(format!("NKI has no {other}")),
    })
}

fn dtype_of(typ: &Type) -> Result<&'static str> {
    match typ {
        Type::Tensor { dtype: own, .. } | Type::Memref { dtype: own, .. } => dtype(own),
        _ => fail("a number has no dtype"),
    }
}

/// Text.
impl Kernel<'_> {
    pub fn line(&mut self, text: String) {
        if self.stray.is_none() && self.is_stray(&text) {
            self.stray = Some(format!("an instruction reaches outside its tile: {text}"));
        }
        self.lines
            .push(format!("{}{text}", "    ".repeat(self.depth)));
    }

    /// Whether an access pattern of an instruction leaves its tile, or the elements that a
    /// partition holds of it. NKI does not say so, and only some of `neuronx-cc`'s checks do.
    fn is_stray(&self, text: &str) -> bool {
        const PATTERN: &str = ".ap(pattern=[[";
        let mut accesses = text.match_indices(PATTERN);
        accesses.any(|(at, _)| {
            let name = text[..at].rsplit(['=', ' ', '(']).next();
            let name = name.and_then(|name| name.split('[').next());
            let Some(&(rows, columns)) = name.and_then(|name| self.declared.get(name)) else {
                return false;
            };
            let (dims, behind) = text[at + PATTERN.len()..]
                .split_once("]]")
                .unwrap_or_default();
            let furthest = dims.split("], [").map(|dim| {
                let (step, count) = dim.split_once(", ").unwrap_or_default();
                let number = |text: &str| text.parse::<i64>().unwrap_or_default();
                number(step) * (number(count) - 1)
            });
            let furthest: Vec<_> = furthest.collect();
            // One that a loop counts is not known here.
            let offset = behind.trim_start_matches(", offset=");
            let offset = offset.split([',', ')']).next().unwrap_or_default();
            let offset = offset.parse::<i64>().unwrap_or_default();
            let along: i64 = furthest[1..].iter().sum();
            offset % columns + along >= columns || offset + furthest[0] + along >= rows * columns
        })
    }

    fn name(&mut self, letter: char) -> String {
        self.count += 1;
        format!("{letter}{}", self.count)
    }

    /// Writes lines one step further in; `pass` where there are none.
    pub fn block(&mut self, write: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        self.depth += 1;
        let before = self.lines.len();
        write(self)?;
        if self.lines.len() == before {
            self.line("pass".into());
        }
        self.depth -= 1;
        Ok(())
    }
}

/// What the kernel is given and gives.
impl Kernel<'_> {
    /// Names the tensors in DRAM that the kernels read, and makes those that they write. Gives
    /// what each of them writes.
    fn find_tensors(&mut self, kernels: &[OpId]) -> Result<Vec<Vec<ValueId>>> {
        let module = self.module;
        let mut all = vec![];
        for &kernel in kernels {
            let (mut read, mut written) = (vec![], vec![]);
            for access in accesses(module, kernel) {
                let known = if access.is_write {
                    &mut written
                } else {
                    &mut read
                };
                let buffer = module.buffer(access.value);
                if !known.contains(&buffer) {
                    known.push(buffer);
                }
            }
            for buffer in read {
                if !self.outputs.contains(&buffer) && !self.inputs.contains(&buffer) {
                    self.inputs.push(buffer);
                }
            }
            for &buffer in &written {
                if !self.outputs.contains(&buffer) {
                    self.outputs.push(buffer);
                }
            }
            all.push(written);
        }
        let named = |name| Buffer {
            name,
            slots: 1,
            held: None,
        };
        for (nth, &buffer) in self.inputs.iter().enumerate() {
            self.buffers.insert(buffer, named(format!("in{nth}")));
        }
        for (nth, buffer) in self.outputs.clone().into_iter().enumerate() {
            let name = format!("out{nth}");
            let typ = &module[buffer].typ;
            let (shape, dtype) = (sizes_text(typ.shape()), dtype_of(typ)?);
            self.line(format!(
                "{name} = nl.ndarray({shape}, dtype={dtype}, buffer=nl.shared_hbm)"
            ));
            self.made.insert(buffer, named(name));
        }
        Ok(all)
    }

    fn allocate(&mut self, op: &Operation) -> Result<()> {
        let value = op.results[0];
        let typ = &self.module[value].typ;
        let (size, slots): (Vec<i64>, i64) = (op.arg("size")?, op.arg("num_slots")?);
        let (slots, copies): (i64, i64) = (slots.max(1), op.arg(COPIES)?);
        let [rows, row] = size[..] else {
            return fail("a tile is rows of elements");
        };
        let name = self.name('t');
        let columns: Option<i64> = op.arg(COLUMNS)?;
        let tile = Tile {
            name: name.clone(),
            rows,
            row,
            copies,
            pitch: columns.unwrap_or(row),
            first: 0,
        };
        let memory = match typ.space() {
            Some(PSUM) => "nl.psum",
            _ => "nl.sbuf",
        };
        // The sums of several rounds: each slice in its place.
        let (banks, in_one) = match (typ.space(), columns) {
            (Some(PSUM), Some(_)) => {
                let slices = ceil(rows, PARTITIONS) * ceil(row, tile.pitch);
                let in_one = self.hardware.slices_in_bank(slices, tile.pitch);
                (ceil(slices, in_one), in_one)
            }
            _ => (slots, 1),
        };
        let is_banks = banks > slots;
        let shape = match is_banks || typ.space() == Some(PSUM) {
            true => [tile.partitions(), in_one * tile.pitch],
            false => [tile.partitions(), tile.width()],
        };
        self.declared.insert(name.clone(), (shape[0], shape[1]));
        // VectorE gives positions as uint32.
        let dtype = match self.positions.contains(&value) {
            true => "nl.uint32",
            false => dtype_of(typ)?,
        };
        let one = format!(
            "nl.ndarray({}, dtype={dtype}, buffer={memory})",
            sizes_text(&shape)
        );
        self.line(match banks {
            1 => format!("{name} = {one}"),
            _ => {
                let all = vec![one; banks as usize];
                format!("{name} = ({})", all.join(", "))
            }
        });
        let held = Some(tile);
        self.buffers.insert(value, Buffer { name, slots, held });
        self.set_once(value)
    }
}

fn sizes_text(sizes: &[i64]) -> String {
    // A kernel takes no tensor without dims.
    let sizes = if sizes.is_empty() { &[1][..] } else { sizes };
    let sizes: Vec<_> = sizes.iter().map(ToString::to_string).collect();
    match sizes.len() {
        1 => format!("({},)", sizes[0]),
        _ => format!("({})", sizes.join(", ")),
    }
}

/// The tiles of a kernel into which a `topk` writes positions.
fn positions_of(module: &Module, kernel: OpId) -> Result<HashSet<ValueId>> {
    let mut tiles = HashSet::new();
    for id in module.walk(module[kernel].regions[0]) {
        let op = &module[id];
        if op.target != ops::DISPATCH {
            continue;
        }
        let inside = &module[op.regions[0]].operations;
        let outs: Vec<ValueId> = op.arg("outs")?;
        let given: Vec<&Arg> = module[inside[inside.len() - 1]].arg("values")?;
        let topks = inside.iter().map(|&op| &module[op]);
        for topk in topks.filter(|op| op.target == ops::TOPK) {
            let positions = Arg::Value(topk.results[1]);
            let written = given.iter().zip(&outs);
            let written = written.filter(|(value, _)| ***value == positions);
            tiles.extend(written.map(|(_, &out)| module.buffer(out)));
        }
    }
    Ok(tiles)
}

/// The operations in their order.
impl Kernel<'_> {
    /// Writes a region. `given` are the variables that its end is assigned to.
    fn region(&mut self, region: RegionId, given: &[String]) -> Result<()> {
        for &op in &self.module[region].operations {
            self.operation(op, given)?;
        }
        Ok(())
    }

    fn operation(&mut self, id: OpId, given: &[String]) -> Result<()> {
        let op = &self.module[id];
        match op.target {
            ops::ALLOC => self.allocate(op),
            ops::FOR => self.repeat(op),
            ops::IF => self.branch(op),
            ops::YIELD => Ok(()),
            ops::SCF_YIELD => {
                // Together: one may be made of another.
                let values: Vec<&Arg> = op.arg("values")?;
                let values = values.into_iter().map(|value| self.number(value));
                let values = values.collect::<Result<Vec<_>>>()?;
                if !given.is_empty() {
                    self.line(format!("{} = {}", given.join(", "), values.join(", ")));
                }
                Ok(())
            }
            ops::DISPATCH => self.dispatch(op),
            target if target == targets().gather_load => self.gather(op),
            target if target == targets().scatter_store => self.scatter(op),
            ops::LOCAL_SCALAR_DENSE => {
                let place = self.place(op.arg("self")?)?;
                self.numbers.insert(op.results[0], place.name);
                self.on_chip.insert(op.results[0]);
                Ok(())
            }
            ops::ASYNC_LOAD => self.load(op),
            ops::FILL => self.set_slots(op),
            ops::ASYNC_STORE => self.store(op),
            ops::SUBVIEW => Ok(()),
            target if is_view(target) => Ok(()),
            _ => self.compute_number(op),
        }
    }

    /// Sets every slot of a tile.
    fn set_slots(&mut self, op: &Operation) -> Result<()> {
        let place = self.place(op.arg("dst")?)?;
        let (own, value): (_, &Arg) = (&self.buffers[&place.buffer], op.arg("value")?);
        let value = match value {
            Arg::Float(value) => number(*value),
            Arg::Int(value) => number(*value as f64),
            _ => return fail("a tile set to a number that is computed"),
        };
        let (slots, Some(tile)) = (own.slots, own.held.clone()) else {
            return fail("a tensor in DRAM that is set");
        };
        let pattern = [(tile.width(), tile.partitions()), (1, tile.width())];
        for slot in 0..slots {
            let name = match slots {
                1 => tile.name.clone(),
                _ => format!("{}[{slot}]", tile.name),
            };
            let into = ap(&name, &pattern, &Sum::default());
            self.line(format!("nisa.memset(dst={into}, value={value})"));
        }
        Ok(())
    }

    fn repeat(&mut self, op: &Operation) -> Result<()> {
        let [lower, upper, step] = ["lower", "upper", "step"].map(|name| op.arg::<&Arg>(name));
        let (lower, upper) = (self.number(lower?)?, upper?);
        if *step? != Arg::Int(1) || lower != "0" {
            return fail("a loop that does not count from 0");
        }
        if let Arg::Value(upper) = upper {
            return self.repeat_on_chip(op, *upper);
        }
        let range = format!("nl.static_range({})", self.number(upper)?);
        let region = op.regions[0];
        let arguments = &self.module[region].arguments;
        let first: Vec<&Arg> = op.arg("init_args")?;
        let mut carried = vec![];
        for value in first {
            let name = self.name('v');
            let first = self.number(value)?;
            self.line(format!("{name} = {first}"));
            carried.push(name);
        }
        let index = self.name('v');
        self.line(format!("{index} = 0"));
        self.numbers.insert(arguments[0], index.clone());
        for (&argument, name) in arguments[1..].iter().zip(&carried) {
            self.numbers.insert(argument, name.clone());
        }
        self.line(format!("for _ in {range}:"));
        self.block(|own| {
            own.region(region, &carried)?;
            own.line(format!("{index} = {index} + 1"));
            Ok(())
        })?;
        for (&result, name) in op.results.iter().zip(carried) {
            self.numbers.insert(result, name);
        }
        Ok(())
    }

    /// A loop to a number that only the chip knows, and so its index too.
    fn repeat_on_chip(&mut self, op: &Operation, upper: ValueId) -> Result<()> {
        let (Some(tile), true) = (
            self.numbers.get(&upper).cloned(),
            self.on_chip.contains(&upper),
        ) else {
            return fail("a loop to a number that is computed");
        };
        if !op.results.is_empty() {
            return fail("a loop on chip that carries numbers");
        }
        let (count, index) = (self.name('v'), self.name('v'));
        self.line(format!("{count} = nisa.register_alloc()"));
        self.line(format!("nisa.register_load({count}, {tile})"));
        let argument = self.module[op.regions[0]].arguments[0];
        self.numbers.insert(argument, index.clone());
        self.on_chip.insert(argument);
        self.line(format!("for {index} in nl.dynamic_range({count}):"));
        self.block(|own| own.region(op.regions[0], &[]))
    }

    fn branch(&mut self, op: &Operation) -> Result<()> {
        let condition = self.number(op.arg("condition")?)?;
        let names: Vec<_> = op.results.iter().map(|_| self.name('v')).collect();
        for (nth, &side) in op.regions.iter().enumerate() {
            self.line(match nth {
                0 => format!("if {condition}:"),
                _ => "else:".into(),
            });
            self.block(|own| own.region(side, &names))?;
        }
        for (&result, name) in op.results.iter().zip(names) {
            self.numbers.insert(result, name);
        }
        Ok(())
    }

    /// What the loop computes from its step.
    fn compute_number(&mut self, op: &Operation) -> Result<()> {
        let args = op.args.iter().filter(|arg| !matches!(arg, Arg::Str(_)));
        if op.target == ops::DELINEARIZE_INDEX {
            let (step, basis): (&Arg, Vec<i64>) = (op.arg("linear")?, op.arg("basis")?);
            let step = self.number(step)?;
            for (nth, &result) in op.results.iter().enumerate() {
                let inside: i64 = basis[nth + 1..].iter().product();
                self.set(result, format!("({step} // {inside}) % {}", basis[nth]));
            }
            return Ok(());
        }
        let args: Vec<_> = args.map(|arg| self.number(arg)).collect::<Result<_>>()?;
        let text = match (op.target, &args[..]) {
            (ops::ADDI, [a, b]) => format!("{a} + {b}"),
            (ops::SUBI, [a, b]) => format!("{a} - {b}"),
            (ops::MULI, [a, b]) => format!("{a} * {b}"),
            (ops::DIVSI, [a, b]) => format!("{a} // {b}"),
            (ops::REMSI, [a, b]) => format!("{a} % {b}"),
            (ops::ANDI, [a, b]) => format!("{a} and {b}"),
            (ops::ORI, [a, b]) => format!("{a} or {b}"),
            (ops::SELECT, [holds, a, b]) => format!("{a} if {holds} else {b}"),
            (ops::CMPI, [a, b]) => {
                let sign = match op.arg::<&str>("predicate")? {
                    "eq" => "==",
                    "ne" => "!=",
                    "slt" => "<",
                    "sle" => "<=",
                    "sgt" => ">",
                    "sge" => ">=",
                    other => return fail(format!("a comparison {other}")),
                };
                format!("{a} {sign} {b}")
            }
            _ => return fail(format!("{} in a kernel", op.target)),
        };
        self.set(op.results[0], text);
        Ok(())
    }

    fn set(&mut self, value: ValueId, text: String) {
        let name = self.name('v');
        self.line(format!("{name} = {text}"));
        self.numbers.insert(value, name);
    }

    pub fn number(&self, arg: &Arg) -> Result<String> {
        Ok(match arg {
            Arg::Int(n) => n.to_string(),
            Arg::Bool(true) => "True".into(),
            Arg::Bool(false) => "False".into(),
            Arg::Value(value) if self.on_chip.contains(value) => {
                return fail("a number that only the chip knows in one of the program");
            }
            Arg::Value(value) => match self.numbers.get(value) {
                Some(name) => name.clone(),
                None => return fail(format!("%{} is no number here", self.module[*value].name)),
            },
            _ => return fail("a number that is none"),
        })
    }

    pub fn sum(&self, arg: &Arg) -> Result<Sum> {
        Ok(match arg {
            Arg::Int(n) => Sum::from(*n),
            Arg::Value(value) if self.on_chip.contains(value) => Sum {
                on_chip: self.numbers.get(value).map(|name| (name.clone(), 1)),
                ..Sum::default()
            },
            _ => Sum {
                terms: vec![(self.number(arg)?, 1)],
                ..Sum::default()
            },
        })
    }
}

/// Where values lie.
impl Kernel<'_> {
    /// The number that every element of a value is, if an instruction holds it.
    pub fn constant(&self, value: ValueId) -> Result<Option<f64>> {
        if self.module[value].typ.space() != Some(Space::Immediate) {
            return Ok(None);
        }
        // One element that is spread, or seen in another shape.
        let mut held = value;
        let is_same = |op: &OpId| {
            let target = self.module[*op].target;
            is_view(target) || target == ops::EXPAND
        };
        while let Some(op) = self.module.maker(held).filter(is_same) {
            held = self.module[op].all_input_values()[0];
        }
        match self.module.contents(held) {
            Some(Contents::Fill(number)) => Ok(Some(number)),
            Some(Contents::CountsFrom(only)) => Ok(Some(only as f64)),
            _ => fail(format!(
                "the constant %{} is not known",
                self.module[value].name
            )),
        }
    }

    /// Where a tile lies, or what the kernel reads of a tensor.
    pub fn place(&self, value: ValueId) -> Result<Place> {
        self.place_among(&self.buffers, value)
    }

    /// Where the kernel writes a tensor.
    pub fn place_made(&self, value: ValueId) -> Result<Place> {
        self.place_among(&self.made, value)
    }

    fn place_among(&self, buffers: &HashMap<ValueId, Buffer>, value: ValueId) -> Result<Place> {
        let module = self.module;
        let typ = &module[value].typ;
        let strides = layout_of(typ).strides;
        let dims = || {
            typ.shape()
                .iter()
                .copied()
                .zip(strides.iter().copied())
                .collect()
        };
        if let Some(own) = buffers.get(&value) {
            return Ok(Place {
                buffer: value,
                name: own.name.clone(),
                offset: Sum::default(),
                dims: dims(),
            });
        }
        let Source::Result(op) = module[value].source else {
            return fail(format!("%{} is no buffer", module[value].name));
        };
        let op = &module[op];
        let source = op.all_input_values()[0];
        let mut place = self.place_among(buffers, source)?;
        let steps = layout_of(&module[source].typ).strides;
        match op.target {
            ops::SUBVIEW => {
                let offsets: Vec<&Arg> = op.arg("offsets")?;
                let has_slots = place.buffer == source && buffers[&source].slots > 1;
                for (dim, (offset, step)) in offsets.into_iter().zip(steps).enumerate() {
                    match has_slots && dim == 0 {
                        true => {
                            let slot = self.number(offset)?;
                            place.name = format!("{}[{slot}]", place.name);
                        }
                        false => place.offset.add(&self.sum(offset)?, step),
                    }
                }
            }
            ops::SELECT_INT | ops::SLICE => {
                let name = match op.target {
                    ops::SLICE => "start",
                    _ => "index",
                };
                let dim: i64 = op.arg("dim")?;
                let dim = dim.rem_euclid(steps.len() as i64) as usize;
                let start: Option<&Arg> = match op.target {
                    ops::SLICE => op.arg(name)?,
                    _ => Some(op.arg(name)?),
                };
                if let Some(start) = start {
                    place.offset.add(&self.sum(start)?, steps[dim]);
                }
            }
            _ => {}
        }
        place.dims = dims();
        Ok(place)
    }

    /// The tile that a place is on chip.
    pub fn tile(&self, place: &Place) -> Result<Tile> {
        let Some(tile) = &self.buffers[&place.buffer].held else {
            return fail("a tensor in DRAM is no tile");
        };
        Ok(Tile {
            name: place.name.clone(),
            ..tile.clone()
        })
    }

    pub fn dtype_of(&self, value: ValueId) -> Result<&'static str> {
        dtype_of(&self.module[value].typ)
    }

    /// A slot of an own tile, by its name in the dispatch.
    pub fn own_tile(&self, value: ValueId, slot: i64) -> Result<Tile> {
        let Some(own) = self.buffers.get(&value) else {
            return fail("an own tile that is not allocated");
        };
        let Some(tile) = &own.held else {
            return fail("an own tile in DRAM");
        };
        let name = match own.slots {
            1 => own.name.clone(),
            slots => format!("{}[{}]", own.name, slot % slots),
        };
        Ok(Tile {
            name,
            ..tile.clone()
        })
    }
}
