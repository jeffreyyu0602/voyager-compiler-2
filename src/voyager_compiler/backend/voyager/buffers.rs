//! Voyager's part of bufferization: how its array runs a tile, and an attention its nest.
//! And the names of its units.
use super::attention;
use crate::codegen::bufferize::attention::Walk;
use crate::codegen::bufferize::{sizes, Allocation, At, Kernel, Kernels, Lowering, Metadata, Nest};
use crate::codegen::ir::module::{fail, Arg, Module, OpId, Result, Space, ValueId};
use crate::codegen::plan::{Buffer, Mapping, MatrixOpUnit, PassId, Units};
use std::collections::HashMap;

/// The array, and the program whose kernels it runs.
pub struct Array<'a> {
    pub module: &'a Module,
    pub kernels: &'a Kernels,
}

impl Lowering for Array<'_> {
    fn allocation(&self, buffer: &Buffer) -> Allocation {
        let shape = buffer.row.map(|row| vec![row]);
        Allocation {
            shape: shape.unwrap_or_else(|| sizes(&buffer.tile)),
            space: Space::Scratchpad,
            attributes: vec![],
        }
    }
    fn pass(
        &self,
        nest: &Nest<'_>,
        m: &mut Module,
        metadata: &mut Metadata,
        pass: PassId,
        at: &At,
    ) -> Result<()> {
        nest.dispatch(m, metadata, &nest.plan().passes[pass], at)
    }
    /// The nest of a flash attention.
    fn scheduled(
        &self,
        kernel: OpId,
        m: &mut Module,
        metadata: &mut Metadata,
        buffers: &HashMap<ValueId, ValueId>,
        outputs: &[ValueId],
    ) -> Result<()> {
        let Some(Kernel::Attention(plan)) = self.kernels.get(&kernel) else {
            return fail("a schedule of another backend");
        };
        let operands = plan.operands.iter();
        let operands = operands.map(|(name, (tensor, _))| (name.clone(), buffers[tensor]));
        let mut nest = attention::Nest {
            name: &self.module[kernel].name,
            walk: Walk {
                from: self.module,
                plan,
            },
            lowering: self,
            operands: operands.collect(),
            output: outputs[0],
            further: outputs[1..].to_vec(),
            tiles: HashMap::new(),
        };
        match nest.walk.is_backward() {
            true => nest.write_backward(m, metadata),
            false => nest.write(m, metadata),
        }
    }
    fn keeps_numbers(&self) -> bool {
        true
    }
    fn streams_first(&self) -> bool {
        true
    }
    fn mapping(&self, own: &Mapping) -> Arg {
        mapping(own)
    }
}

/// The loops of the array, as `Mapping` lists them.
const LOOPS: [&str; 7] = ["FX", "FY", "OX", "OY", "OC", "IC", "ON"];
/// Its levels that the runtime is told of: L1 and the scratchpad.
const LEVELS: [usize; 2] = [1, 2];

/// As the program names them.
pub fn units(units: &Units) -> Vec<&'static str> {
    let matrix_op = units.matrix_op.map(|unit| match unit {
        MatrixOpUnit::Array => "array",
        MatrixOpUnit::MatrixVector => "matrix_vector",
    });
    let sparse = units.sparse.then_some("sparse");
    let vector = units.vector.then_some("vector");
    [matrix_op, sparse, vector].into_iter().flatten().collect()
}

/// At each level, the loops that have a place there, in their order, with the
/// blocks each steps.
fn mapping(mapping: &Mapping) -> Arg {
    let levels = LEVELS.map(|level| {
        let at = |place| {
            mapping
                .orders
                .iter()
                .position(|order| order[level] == place)
        };
        let loops = (0..).map_while(at).map(|l| {
            let blocks = Arg::Int(mapping.blocks[l][level]);
            Arg::List(vec![Arg::Str(LOOPS[l].into()), blocks])
        });
        Arg::List(loops.collect())
    });
    Arg::List(levels.to_vec())
}
