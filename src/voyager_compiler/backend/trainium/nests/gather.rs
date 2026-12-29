//! Rows of a table by their positions: one `gather_load`. The positions of an index can
//! count from the end.
use super::{create, views_ahead, Core};
use crate::backend::trainium::dialect::targets;
use crate::codegen::bufferize::dispatch::{dispatch, dtype};
use crate::codegen::bufferize::{At, Metadata, Nest};
use crate::codegen::ir::module::{fail, Arg, Dtype, Module, Result, Type, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::plan::{Operand, PassId};
use indexmap::IndexMap;

impl Core<'_> {
    /// Loads the rows that a pass takes of its table.
    pub(super) fn gather(
        &self,
        nest: &Nest<'_>,
        m: &mut Module,
        metadata: &mut Metadata,
        id: PassId,
        at: &At,
    ) -> Result<()> {
        let pass = &nest.plan().passes[id];
        let (read, outs) = nest.tiles_of(m, pass, at)?;
        let ahead = views_ahead(nest, m, pass, &read, at)?;
        let Some((op, _)) = pass.ops.iter().zip(&ahead).find(|(_, view)| view.is_none()) else {
            return fail("a gather of nothing");
        };
        let given = op.operands.iter().map(|operand| match *operand {
            Operand::Read(from) => match read[usize::from(from)] {
                Arg::Value(buffer) => Some(buffer),
                _ => None,
            },
            Operand::Made { op, .. } => ahead[usize::from(op)],
            Operand::None => None,
        });
        let given: Vec<_> = given.collect();
        let [Some(table), Some(mut positions)] = given[..] else {
            return fail("a gather by several positions");
        };
        if let [("places", tile)] = self.scratch(nest, id)[..] {
            let rows = m.shape(table)[0];
            positions = from_the_end(m, metadata, positions, tile, rows)?;
        }
        // The ops behind it may see a row in another shape.
        let own = m.shape(table)[1..].to_vec();
        let rows = [m.shape(positions).to_vec(), own].concat();
        let into = m.reshaped(outs[0], &rows)?;
        let first = vec![Arg::Int(0); m.shape(table).len() - 1];
        let args = vec![
            Arg::Value(table),
            Arg::Value(into),
            Arg::List(first),
            Arg::Value(positions),
        ];
        let target = targets().gather_load;
        m.create_node(target, args, IndexMap::new(), vec![], vec![], "gather_load")?;
        Ok(())
    }
}

/// The positions in a tile of their own, those below zero from the end of so many rows on:
/// a compare, which gives 1 there, and a sum with as often the rows.
fn from_the_end(
    m: &mut Module,
    metadata: &mut Metadata,
    positions: ValueId,
    tile: ValueId,
    rows: i64,
) -> Result<ValueId> {
    let shape = m.shape(positions).to_vec();
    let count: i64 = shape.iter().product();
    let tile = m.subview(tile, vec![Arg::Int(0); 2], &[count, 1], &[1, 1], &[])?;
    let tile = m.reshaped(tile, &shape)?;
    let stored = dtype(&m[positions].typ);
    let typed = |dtype: &str| Type::Tensor {
        shape: shape.clone(),
        dtype: Dtype(dtype.into()),
    };
    let named = |name: &str, arg: Arg| IndexMap::from([(name.to_string(), arg)]);
    dispatch(
        m,
        metadata,
        vec![positions],
        &[tile],
        None,
        &[],
        |m, _, tensors| {
            let args = vec![tensors[&positions].clone(), Arg::Int(0)];
            let is_below = ops::LT_SCALAR;
            let below = create(m, is_below, args, IndexMap::new(), typed("bool"), "below")?;
            let how = named("dtype", Arg::Dtype(stored.clone()));
            let args = vec![Arg::Value(below)];
            let ones = create(m, ops::CAST, args, how, typed(&stored.0), "ones")?;
            Ok(vec![Arg::Value(ones)])
        },
    )?;
    dispatch(
        m,
        metadata,
        vec![positions, tile],
        &[tile],
        None,
        &[],
        |m, _, tensors| {
            let args = vec![tensors[&positions].clone(), tensors[&tile].clone()];
            let how = named("alpha", Arg::Int(rows));
            let places = create(m, ops::ADD, args, how, typed(&stored.0), "places")?;
            Ok(vec![Arg::Value(places)])
        },
    )?;
    Ok(tile)
}
