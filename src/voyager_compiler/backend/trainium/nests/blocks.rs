//! The loop nest of a `block_gemm`: that of one block, in a loop to the count that is read
//! at run time. Ahead of each block come the positions of its rows and the number of its
//! expert; its rows are gathered by them, and those of its result scattered.
use super::{works_of, Core};
use crate::backend::trainium::dialect::targets;
use crate::backend::trainium::hardware::Hardware;
use crate::codegen::bufferize::create::ints;
use crate::codegen::bufferize::{self, Block, Metadata};
use crate::codegen::ir::module::{fail, Arg, Dtype, Module, OpId, Result, Space, Type, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::memory::Widths;
use crate::codegen::planning::refusal::Refusal;
use indexmap::IndexMap;
use std::collections::HashMap;

/// The nest of one `block_gemm`.
pub struct Nest<'a> {
    from: &'a Module,
    op: OpId,
    /// With its plan as the program has it.
    block: Block,
    works: Vec<super::Work>,
}

/// How the rows of a block come and go: by the positions in a tile.
pub struct Rows {
    /// So many rows of the input, as the block's kernel sees them, and all of it.
    pub input: ValueId,
    all: ValueId,
    /// The same of each result.
    outputs: Vec<[ValueId; 2]>,
    positions: ValueId,
}

impl<'a> Nest<'a> {
    pub fn of(
        from: &'a Module,
        widths: &Widths,
        op: OpId,
        block: &Block,
        hardware: &Hardware,
    ) -> std::result::Result<Self, Refusal> {
        let mut block = block.clone();
        let own = &mut block.planned;
        let (plan, works) = works_of(
            &block.module,
            &block.dtypes,
            widths,
            block.kernel,
            &own.plan,
            hardware,
        )?;
        own.plan = plan;
        Ok(Self {
            from,
            op,
            block,
            works,
        })
    }

    /// Fills the kernel's region. `buffers`: by value around the region, its buffer; `outputs`:
    /// those of the results, which all have the same rows.
    pub fn write(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        buffers: &HashMap<ValueId, ValueId>,
        outputs: &[ValueId],
    ) -> Result<()> {
        let argument = |name| -> Result<ValueId> {
            let value: ValueId = self.from[self.op].arg(name)?;
            match buffers.get(&value) {
                Some(&buffer) => Ok(buffer),
                None => fail(format!("{name} of the experts is computed beside them")),
            }
        };
        let [input, weight, experts, rows, count] = [
            "input",
            "weight",
            "block_expert",
            "block_rows",
            "block_count",
        ]
        .map(argument);
        let (input, weight, experts, rows, count) = (input?, weight?, experts?, rows?, count?);
        let size = m.shape(rows)[1];
        let positions = |m: &mut Module, rows, name: &str| {
            let dtype = Dtype("int32".into());
            m.alloc(&[rows, 1], &dtype, Space::Scratchpad, 1, name)
        };
        let blocks = positions(m, 1, "blocks_tile")?;
        let expert = positions(m, 1, "expert_tile")?;
        let positions = positions(m, size, "positions_tile")?;
        let first = m.reshaped(blocks, &[1])?;
        m.load(count, first, vec![Arg::Int(0)], vec![])?;
        let end = m.read_number(first)?;
        let of_block = |m: &mut Module, tensor| {
            let columns = m.shape(tensor)[1];
            let first = vec![Arg::Int(0); 2];
            m.subview(tensor, first, &[size, columns], &[1, 1], &[])
        };
        let seen = outputs.iter().map(|&all| Ok([of_block(m, all)?, all]));
        let seen = seen.collect::<Result<_>>()?;
        let mut lowering = Core::default();
        lowering.works.insert(self.block.kernel, self.works.clone());
        lowering.rows = Some(Rows {
            input: of_block(m, input)?,
            all: input,
            outputs: seen,
            positions,
        });
        let region = m.fill(vec![("block", Type::Index)], |m, given| {
            let block = Arg::Value(given[0]);
            let into = m.reshaped(positions, &[1, size])?;
            m.load(rows, into, vec![block.clone(), Arg::Int(0)], vec![])?;
            let into = m.reshaped(expert, &[1])?;
            m.load(experts, into, vec![block], vec![])?;
            let number = m.read_number(into)?;
            let own = vec![Arg::Value(weight), Arg::Int(0), number];
            let own = m.create_view(ops::SELECT_INT, own, "own_weight")?;
            self.write_block(m, metadata, &lowering, own)?;
            m.end(ops::SCF_YIELD, vec![])
        })?;
        let trips = vec![Arg::Int(0), end, Arg::Int(1)];
        m.create_node(
            ops::FOR,
            trips,
            IndexMap::new(),
            vec![region],
            vec![],
            "blocks",
        )?;
        Ok(())
    }

    fn write_block(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        lowering: &Core<'_>,
        weight: ValueId,
    ) -> Result<()> {
        let Some(rows) = &lowering.rows else {
            return fail("a block without rows");
        };
        let mut nest = bufferize::Nest {
            from: &self.block.module,
            held: &self.block.dtypes,
            kernel: self.block.kernel,
            planned: &self.block.planned,
            lowering,
            inputs: vec![rows.input, weight],
            numbers: Default::default(),
            results: rows.outputs.iter().map(|&[seen, _]| seen).collect(),
            matrix: None,
            blocks: Default::default(),
            tiles: vec![],
            own: vec![],
            steps: Arg::Int(self.block.planned.plan.steps()),
        };
        nest.write(m, metadata)
    }
}

impl Rows {
    /// All of the result of which the block's kernel sees some rows as `seen`.
    pub fn whole(&self, seen: ValueId) -> Option<ValueId> {
        let mut outputs = self.outputs.iter();
        outputs.find(|own| own[0] == seen).map(|own| own[1])
    }

    pub fn gather(
        &self,
        m: &mut Module,
        into: ValueId,
        starts: Vec<Arg>,
        how: Vec<(&str, Arg)>,
    ) -> Result<()> {
        self.copy(m, targets().gather_load, [self.all, into], starts, how)
    }

    pub fn scatter(
        &self,
        m: &mut Module,
        ends: [ValueId; 2],
        starts: Vec<Arg>,
        how: Vec<(&str, Arg)>,
    ) -> Result<()> {
        self.copy(m, targets().scatter_store, ends, starts, how)
    }

    fn copy(
        &self,
        m: &mut Module,
        target: Target,
        ends: [ValueId; 2],
        mut starts: Vec<Arg>,
        how: Vec<(&str, Arg)>,
    ) -> Result<()> {
        // An order that is given may be the one that the rows have.
        let in_order = ints(&(0..starts.len() as i64).collect::<Vec<_>>());
        let is_moved = |(name, arg): &(&str, Arg)| *name != "permutation" || *arg != in_order;
        if how.iter().any(is_moved) || starts.remove(0) != Arg::Int(0) {
            return fail("rows by position in parts, or moved");
        }
        let args = vec![
            Arg::Value(ends[0]),
            Arg::Value(ends[1]),
            Arg::List(starts),
            Arg::Value(self.positions),
        ];
        m.create_node(target, args, IndexMap::new(), vec![], vec![], "rows")?;
        Ok(())
    }
}
