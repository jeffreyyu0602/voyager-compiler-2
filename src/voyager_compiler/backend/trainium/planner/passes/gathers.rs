//! Rows of a table by their positions: one copy brings each to its partition
//! (`planner/README.md`, section 2).
use super::Walk;
use crate::codegen::plan::{Few, Placed, TileOp};
use crate::codegen::planning::kernel::{From, Step};
use crate::codegen::planning::refusal::Refusal;

impl<'a> Walk<'a> {
    pub(super) fn gather(&mut self, step: &'a Step) -> Result<(), Refusal> {
        let [table, positions] = &step.operands[..] else {
            return Err(Refusal::unbuilt("a gather by several positions"));
        };
        // The copy reads the table in DRAM, as it lies there: no tile holds it.
        if !matches!(table.from, From::Constant(_)) || table.expand.is_some() {
            return Err(Refusal::unbuilt("rows of what the kernel moves or makes"));
        }
        let places = self.draft.sizes(&positions.dims);
        let count = places.last().copied().unwrap_or(1);
        if places.iter().product::<i64>() != count || count > self.hardware.partitions {
            return Err(Refusal::limit("more positions than partitions"));
        }
        let value = step.results[0];
        let row = |sizes: &[i64]| sizes[places.len()..].iter().product::<i64>();
        let sizes = self.sizes_of(value);
        if row(&sizes) != row(self.kernel.module.shape(value)) {
            return Err(Refusal::limit("a part of each row of a table"));
        }
        let mut open = self.draft.open_pass(value);
        let table = self
            .draft
            .held_of(table)
            .and_then(|held| self.draft.read(&mut open, table, held))?;
        let positions = self.read(&mut open, step.op, positions, &places, 1)?;
        let operands = Few::collect([table, positions])?;
        self.draft.push(
            &mut open,
            TileOp::Op(step.op),
            operands,
            &sizes,
            Placed::None,
        )?;
        let given = [(value, open.last)];
        self.close(&mut open, &given, |_, _| row(&sizes))
    }
}
