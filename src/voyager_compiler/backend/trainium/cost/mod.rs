//! The price of a plan: a time in ns and the bytes moved in DRAM (`cost.md`).
use super::hardware::Hardware;
use super::instructions::{Instruction, Rate, Swap, Work};
use super::planner::padded_row;
use crate::codegen::plan::{lcm, Buffer, Cost, DmaCopy, Layout, Plan, Steps, Window};
use crate::codegen::planning::kernel::Kernel;
use crate::codegen::planning::refusal::Refusal;
use copies::{Copied, Inside, Rows};

pub mod attention;
pub mod copies;
pub mod host;

/// How long a step waits for a copy that is due on it, beside its work.
const WAIT: f64 = 650.;
/// The same if matmuls read the tiles to the end.
const PRODUCT_WAIT: f64 = 1950.;

/// The input of a matrix op that the weight is.
const WEIGHT: usize = 1;
const POSITION_BYTES: i64 = 4;

/// A copy that a plan makes again and again.
struct Due {
    times: i64,
    ns: f64,
    is_load: bool,
    /// The DMA instructions that one is made of.
    pieces: i64,
}

pub fn price(
    kernel: &Kernel<'_>,
    plan: &Plan,
    works: &[Work],
    banks: i64,
    hardware: &Hardware,
) -> Result<Cost, Refusal> {
    let steps = plan.steps();
    let mut busy = Busy::default();
    for (&pass, work) in plan.order.iter().zip(works) {
        let share = plan.times(&plan.passes[pass].on) as f64 / steps as f64;
        busy.add_work(work, share, banks, hardware)?;
    }
    let mut due: Vec<Due> = vec![];
    let mut bytes = 0.;
    // By copy, whether its tile has one long dim.
    let mut is_row = vec![];
    let mut waits = false;
    for moved in copies_of(plan)? {
        let times = plan.times(&moved.on);
        waits |= times > 1 && moved.buffer.slots == 1;
        let copied = copied(plan, &moved, hardware);
        let Moved {
            buffer,
            copy,
            is_load,
            ..
        } = moved;
        bytes += copied.bytes * times as f64;
        if copy.moves.pad.is_some() {
            for (share, set) in fill_of(plan, buffer, copy, hardware) {
                busy.add(share * times as f64 / steps as f64, set, false, hardware);
            }
        }
        if copy.is_staged {
            let (sizes, _) = copies::landed(buffer, copy);
            let work = Work {
                swap: Some(Swap::of_tile(&sizes, buffer.stored_as)),
                ..Work::default()
            };
            busy.add_work(&work, times as f64 / steps as f64, banks, hardware)?;
        }
        if !is_load {
            // ScalarE issues each store but the last.
            let share = (times - 1) as f64 / steps as f64;
            busy.scalar += share * hardware.dma_store_issue_ns;
        }
        due.push(Due {
            times,
            ns: copied.ns,
            is_load,
            pieces: copied.instructions.ceil() as i64,
        });
        let elements = copy.landed(buffer).iter().map(|dim| dim.size);
        let longest = elements.clone().max().unwrap_or(1);
        is_row.push(elements.product::<i64>() == longest);
    }
    let mut order = plan.order.iter().zip(works);
    if let Some((&pass, _)) = order.find(|(_, work)| work.is_gather) {
        // Its copies run one after the other: positions, rows, store.
        let pass = &plan.passes[pass];
        let (rows, times) = (&plan.buffers[pass.writes[0].into], plan.times(&pass.on));
        let copied = copies::gathered(rows, hardware);
        let all = due.iter().map(|due| due.times as f64 * due.ns);
        let time = all.sum::<f64>() + times as f64 * copied.ns + steps as f64 * busy.vector;
        return Ok(Cost {
            cycles: hardware.cycles(time + hardware.dram_access_latency),
            dram_bytes: (bytes + times as f64 * copied.bytes).round() as i64,
        });
    }
    if waits {
        // A tile without a second slot: each step loads, computes and stores.
        let all: f64 = due.iter().map(|due| due.times as f64 * due.ns).sum();
        let step = busy.longest() + hardware.dram_access_latency;
        return Ok(Cost {
            cycles: hardware.cycles(all + steps as f64 * step),
            dram_bytes: bytes.round() as i64,
        });
    }
    let wait = match kernel.matrix_op {
        Some(_) => PRODUCT_WAIT,
        None => WAIT,
    };
    let time = match has_one_row(kernel, plan) {
        true => one_row(due, &is_row, busy.longest(), wait, steps, hardware),
        false => all_steps(&due, busy.longest(), wait, steps, None, hardware),
    };
    Ok(Cost {
        cycles: hardware.cycles(time),
        dram_bytes: bytes.round() as i64,
    })
}

/// What so many blocks of a `block_gemm` cost, of which `plan` is one, at `cost`. Which rows each
/// has and of which expert come by loads of their own, as does the count of the blocks.
/// Of `[all, size]` rows, a block has as many as it can hold, `size`, or fewer.
pub fn of_blocks(
    plan: &Plan,
    cost: Cost,
    [all, size]: [i64; 2],
    blocks: f64,
    hardware: &Hardware,
) -> Result<Cost, Refusal> {
    // The bytes of the weight move with each block, those of a row once.
    let (mut of_block, mut of_rows) = (0., 0.);
    for moved in copies_of(plan)? {
        let bytes = copied(plan, &moved, hardware).bytes * plan.times(&moved.on) as f64;
        match moved.copy.tensor == WEIGHT && moved.is_load {
            true => of_block += bytes,
            false => of_rows += bytes / size as f64,
        }
    }
    let places = (size + 1) * POSITION_BYTES;
    let time = cost.cycles as f64 / hardware.frequency + 2. * hardware.dma_issue_ns;
    let bytes = blocks * (of_block + places as f64) + all as f64 * of_rows;
    Ok(Cost {
        cycles: hardware.cycles(blocks * time + hardware.dma_issue_ns),
        dram_bytes: bytes.round() as i64 + POSITION_BYTES,
    })
}

/// How long each engine works in a step.
#[derive(Default)]
struct Busy {
    tensor: f64,
    vector: f64,
    scalar: f64,
    simd: f64,
    /// What waits for what is ahead of it.
    sequential: f64,
}

impl Busy {
    fn add_work(
        &mut self,
        work: &Work,
        share: f64,
        banks: i64,
        hardware: &Hardware,
    ) -> Result<(), Refusal> {
        for &(times, instruction) in &work.instructions {
            self.add(
                times as f64 * share,
                instruction,
                work.is_sequential,
                hardware,
            );
        }
        if let Some(swap) = &work.swap {
            if banks < 1 {
                return Err(Refusal::limit("no bank of PSUM is free for a swap"));
            }
            for (times, instruction) in swap.instructions(hardware.psum_bank_bytes, hardware) {
                self.add(times as f64 * share, instruction, false, hardware);
            }
        }
        Ok(())
    }

    /// Adds the instructions of a work that has no swap apart.
    fn add_all(&mut self, work: &Work, hardware: &Hardware) {
        for &(times, own) in &work.instructions {
            self.add(times as f64, own, false, hardware);
        }
    }

    fn add(&mut self, times: f64, own: Instruction, is_sequential: bool, hardware: &Hardware) {
        // The next instruction of VectorE starts before this one ends.
        let overlap = match own {
            Instruction::Vector { .. } if !is_sequential => hardware.vector_overlap_ns,
            _ => 0.,
        };
        let ns = times * (ns(own, hardware) - overlap).max(0.);
        match own {
            _ if is_sequential => self.sequential += ns,
            Instruction::Tensor { .. } => self.tensor += ns,
            Instruction::Vector { .. } => self.vector += ns,
            Instruction::Scalar { .. } => self.scalar += ns,
            Instruction::Simd { .. } => self.simd += ns,
        }
    }

    fn longest(&self) -> f64 {
        let engines = [self.tensor, self.vector, self.scalar, self.simd];
        engines.into_iter().fold(0., f64::max) + self.sequential
    }
}

/// How long an instruction takes by itself.
pub fn ns(instruction: Instruction, hardware: &Hardware) -> f64 {
    match instruction {
        Instruction::Tensor { columns, rate } => {
            (columns as f64 / rate + hardware.tensor_overhead_cycles) / hardware.frequency
        }
        Instruction::Vector {
            elements,
            rate,
            columns,
        } => {
            let (rate, start) = match rate {
                Rate::Quick => (hardware.vector_elements_one_16, hardware.vector_start_ns),
                Rate::Double => (hardware.vector_elements_16, hardware.vector_start_ns),
                Rate::Widening => (hardware.vector_elements_widened, hardware.vector_start_ns),
                Rate::Single => (hardware.vector_elements_32, hardware.vector_start_ns),
                Rate::Reciprocal => (hardware.vector_reciprocals, hardware.vector_start_ns),
                Rate::Aggregate => (hardware.vector_aggregated, hardware.vector_start_ns),
                Rate::Set => (hardware.vector_elements_set, hardware.vector_set_ns),
            };
            elements as f64 / rate / hardware.vector_ghz
                + start
                + columns as f64 * hardware.vector_column_ns
        }
        Instruction::Simd { elements } => {
            elements as f64 / hardware.vector_elements_32 / hardware.vector_ghz
                + hardware.simd_overhead_ns
        }
        Instruction::Scalar { elements } => {
            elements as f64 / hardware.scalar_elements / hardware.scalar_ghz
                + hardware.scalar_overhead_ns
        }
    }
}

/// A copy that a plan makes: of a tile or of a part of it, and on which steps.
pub struct Moved<'a> {
    pub buffer: &'a Buffer,
    pub copy: &'a DmaCopy,
    pub part: Option<&'a Window>,
    pub on: Steps,
    pub is_load: bool,
}

/// Every copy of a plan.
pub fn copies_of(plan: &Plan) -> Result<Vec<Moved<'_>>, Refusal> {
    let mut copies: Vec<Moved<'_>> = vec![];
    for buffer in plan.buffers.iter() {
        if let Some(load) = &buffer.load {
            copies.push(Moved {
                buffer,
                copy: load,
                part: None,
                on: plan.load_steps(buffer, load)?,
                is_load: true,
            });
        }
        if let Some(store) = &buffer.store {
            copies.push(Moved {
                buffer,
                copy: store,
                part: None,
                on: plan.store_steps(buffer, store)?,
                is_load: false,
            });
        }
    }
    for pass in plan.passes.iter() {
        for (parts, is_load) in [(&pass.loads, true), (&pass.stores, false)] {
            for part in parts {
                copies.push(Moved {
                    buffer: &plan.buffers[part.buffer],
                    copy: &part.copy,
                    part: Some(&part.part),
                    on: part.copy.on,
                    is_load,
                });
            }
        }
    }
    Ok(copies)
}

/// What a copy costs, of a padded load on average over its blocks.
pub fn copied(plan: &Plan, moved: &Moved, hardware: &Hardware) -> Copied {
    let &Moved {
        buffer,
        copy,
        part,
        is_load,
        ..
    } = moved;
    if copy.moves.pad.is_none() {
        return copies::price(buffer, copy, is_load, part, None, hardware);
    }
    let mut all = Copied::default();
    for (share, inside) in padded(plan, buffer, copy) {
        let inside: Vec<i64> = inside.iter().map(|own| own[1]).collect();
        let own = copies::price(buffer, copy, is_load, part, Some(&inside), hardware);
        all.ns += share * own.ns;
        all.bytes += share * own.bytes;
        all.instructions += share * own.instructions;
    }
    all
}

/// What the blocks of a load have inside of the tensor, of each dim, as the share of the
/// blocks that have it.
fn padded(plan: &Plan, buffer: &Buffer, copy: &DmaCopy) -> Vec<(f64, Vec<Inside>)> {
    let mut all = vec![(1., vec![])];
    for (nth, dim) in copy.landed(buffer).iter().enumerate() {
        let Some(pad) = &copy.moves.pad else {
            all.iter_mut().for_each(|own| own.1.push([0, dim.size]));
            continue;
        };
        let pitch = copy.moves.pitch.map_or(dim.size, |pitch| pitch[nth]);
        let bounds = [pad.before[nth], pad.bounds[nth]];
        let cases = copies::inside(plan.blocks(dim), pitch, dim.size, bounds);
        let with = |own: &(f64, Vec<Inside>), case: &(f64, Inside)| {
            (own.0 * case.0, [&own.1[..], &[case.1]].concat())
        };
        all = all
            .iter()
            .flat_map(|own| cases.iter().map(|case| with(own, case)))
            .collect();
    }
    all
}

/// What GpSimd sets of the blocks of a tile that a load does not fill, each with the share of
/// the blocks that it is set of.
pub fn fill_of(
    plan: &Plan,
    buffer: &Buffer,
    copy: &DmaCopy,
    hardware: &Hardware,
) -> Vec<(f64, Instruction)> {
    let row = copies::row_landed(buffer, copy);
    let sizes: Vec<i64> = copy.landed(buffer).iter().map(|dim| dim.size).collect();
    let tile = Rows {
        rows: sizes.iter().product::<i64>() / row,
        row,
        copies: match buffer.layout {
            Some(Layout::Rows { copies, .. }) => copies,
            _ => 1,
        },
        pitch: padded_row(buffer.stored_as, row),
    };
    // One that is swapped behind the load has the runs of DRAM along the partitions.
    let order: Vec<usize> = match copy.is_staged {
        true => {
            let (first, last) = (copies::first_of_run(&sizes, &copy.strides), sizes.len() - 1);
            (0..first).chain([last]).chain(first..last).collect()
        }
        false => (0..sizes.len()).collect(),
    };
    let sizes: Vec<i64> = order.iter().map(|&dim| sizes[dim]).collect();
    let mut all = vec![];
    for (share, inside) in padded(plan, buffer, copy) {
        let inside: Vec<Inside> = order.iter().map(|&dim| inside[dim]).collect();
        for set in copies::outside(tile, &sizes, &inside, hardware) {
            let elements = set.elements();
            all.push((share, Instruction::Simd { elements }));
        }
    }
    all
}

/// Whether a kernel has a matrix op of one row.
fn has_one_row(kernel: &Kernel<'_>, plan: &Plan) -> bool {
    kernel.matrix_op.as_ref().is_some_and(|matrix_op| {
        let rows = (matrix_op.batch..matrix_op.features).map(|dim| plan.tile[dim]);
        matrix_op.window.is_none() && rows.product::<i64>() == 1
    })
}

/// The time of a matrix op of one row. Its tiles of one row are copied beside the weight, and
/// count only in the total. The work of the last step begins while the weight lands.
fn one_row(
    due: Vec<Due>,
    is_row: &[bool],
    work: f64,
    wait: f64,
    steps: i64,
    hardware: &Hardware,
) -> f64 {
    let latency = hardware.dram_access_latency;
    let mut places = is_row.iter();
    let (rows, weights): (Vec<Due>, Vec<Due>) = due
        .into_iter()
        .partition(|_| places.next().copied().unwrap_or(false));
    let copied: f64 = weights.iter().map(|due| due.ns).sum();
    let pieces = weights.iter().map(|due| due.pieces).sum::<i64>().max(1);
    let last = (2. * work - copied).min(work);
    let last = last.max(work / pieces as f64 + latency);
    let beside: f64 = rows.iter().map(|due| due.ns * due.times as f64).sum();
    let time = all_steps(&weights, work, wait, steps, Some(last), hardware);
    time.max(beside + latency)
}

/// The time of all steps, each of which works so long; `last` is the time of the last one,
/// if that is another one.
fn all_steps(
    due: &[Due],
    work: f64,
    wait: f64,
    steps: i64,
    last: Option<f64>,
    hardware: &Hardware,
) -> f64 {
    let sum = |is_it: &dyn Fn(&Due) -> bool| -> f64 {
        let own = due.iter().filter(|due| is_it(due));
        own.map(|due| due.ns).sum()
    };
    let step = |due: f64| match due > 0. {
        true => work.max(due).max((work + due + wait) / 2.),
        false => work,
    };
    let around = sum(&|due| due.is_load) + hardware.dram_access_latency + sum(&|due| !due.is_load);
    if steps == 1 {
        return around + last.unwrap_or(work);
    }
    // A copy that is made so many times is due on every so manieth step.
    let every = |due: &Due| steps / due.times.max(1);
    let mut periods: Vec<i64> = due.iter().map(every).filter(|&own| own > 1).collect();
    periods.sort_unstable();
    periods.dedup();
    let always = |is_load: bool| sum(&move |due| every(due) == 1 && (due.is_load || !is_load));
    let (loads, all) = (always(true), always(false));
    let mut time = around;
    // The steps behind the first on which exactly these periods end.
    let mut only_always = steps - 1;
    for which in 1..1usize << periods.len() {
        let own = |nth: usize| which >> nth & 1 == 1;
        let count = exactly(&periods, which, steps);
        let extra = sum(&|due| {
            let nth = periods.iter().position(|&period| period == every(due));
            nth.is_some_and(own)
        });
        time += count as f64 * step(all + extra);
        only_always -= count;
    }
    // One of the others has nothing to store yet, and one more nothing to load.
    if only_always > 0 {
        time += (only_always - 1) as f64 * step(all) + step(loads);
    }
    time + last.unwrap_or_else(|| step(all - loads))
}

/// On how many of the steps behind the first those of `which` periods end, and no other.
fn exactly(periods: &[i64], which: usize, steps: i64) -> i64 {
    let ending = |set: usize| {
        let own = (0..periods.len()).filter(|nth| set >> nth & 1 == 1);
        let every = own.fold(1, |every, nth| lcm(every, periods[nth]));
        (steps - 1) / every
    };
    let others = !which & ((1 << periods.len()) - 1);
    let mut count = 0;
    let mut set = others;
    loop {
        let sign = if set.count_ones() % 2 == 0 { 1 } else { -1 };
        count += sign * ending(which | set);
        if set == 0 {
            return count;
        }
        set = (set - 1) & others;
    }
}
