//! Turns every kernel of a program into the loop nest its plan asks for.
use crate::program::{Arg, Body, OpId, OpKind, Program, Source, Step};
use crate::refusal::Refusal;

mod attention;
mod in_place;
mod index;
mod kernel;
mod names;
mod sparse;

/// Puts a loop nest in the place of every kernel.
///
/// Returns each nest as a body by itself, which runs the kernel alone: its
/// inputs are what the kernel reads, its results those of the kernel, and
/// behind them the table of a sparse matrix it packs.
pub fn build_nests(program: &mut Program) -> Result<Vec<Body>, Refusal> {
    let given = program.steps();
    let mut builder = Builder {
        program,
        tables: sparse::Tables::new(),
        nests: vec![],
    };
    let mut steps = vec![];
    for step in given {
        let Step::Op(op) = step else {
            steps.push(step);
            continue;
        };
        let known = builder.program.values.len();
        let ops = builder.expand(op)?;
        // What a nest brings along stands where the kernel does.
        let values = builder.program.values.iter().enumerate().skip(known);
        let brought = values.filter(|(_, value)| matches!(value.source, Source::Weight { .. }));
        steps.extend(brought.map(|(v, _)| Step::Given(v)));
        steps.extend(ops.into_iter().map(Step::Op));
    }
    let Builder {
        program, mut nests, ..
    } = builder;
    let own = program.bodies.len();
    program.bodies.append(&mut nests);
    program.renumber(&steps);
    Ok(program.bodies.split_off(own))
}

/// Has the nests work on the tensors of the program: stores what they make
/// where it is kept, and tells where each value lies and what each op is called.
pub fn finish(program: &mut Program) -> Result<(), Refusal> {
    in_place::store_in_place(program)?;
    in_place::views_to_windows(program)?;
    in_place::merge_repeats(program);
    in_place::place_values(program);
    names::name_ops(program);
    Ok(())
}

struct Builder<'a> {
    program: &'a mut Program,
    tables: sparse::Tables,
    nests: Vec<Body>,
}

impl Builder<'_> {
    /// The ops that stand in the place of one: the nest of a kernel, else the op
    /// itself, with nests for the kernels in its bodies.
    fn expand(&mut self, op: OpId) -> Result<Vec<OpId>, Refusal> {
        let program = &mut *self.program;
        let order = match program[op].kind {
            OpKind::Kernel(_) => kernel::nest(program, op, &mut self.tables)?,
            OpKind::AttentionKernel(..) => attention::nest(program, op)?,
            _ => {
                for body in program[op].bodies().collect::<Vec<_>>() {
                    let mut order = vec![];
                    for op in std::mem::take(&mut self.program.bodies[body].order) {
                        order.extend(self.expand(op)?);
                    }
                    self.program.bodies[body].order = order;
                }
                return Ok(vec![op]);
            }
        };
        let kernel = &program[op];
        let table = kernel.results.iter().find_map(|v| self.tables.get(v));
        let results = kernel.results.iter().chain(table);
        self.nests.push(Body {
            order: order.clone(),
            inputs: kernel.operands().collect(),
            results: results.map(|&v| Arg::Value(v)).collect(),
        });
        Ok(order)
    }
}
