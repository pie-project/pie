use poem_compiler::{ArenaMap, Placement};
use poem_ir::{Dtype, ValueId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub offset: u64,
    /// What the fire's rows take.
    pub bytes: u64,
    /// The value's placement in the map, its capacity there: what a view of
    /// it binds, so one view serves every fire of the map. No value live
    /// beside it lies in these bytes ([`ArenaMap::clashes`]).
    pub room: u64,
    pub rows: u32,
    pub width: u32,
    pub dtype: Dtype,
}

#[must_use]
pub fn rect(map: &ArenaMap, value: ValueId, rows: poem_compiler::FireRows) -> Option<Rect> {
    let root = map.root(value);
    let Some(Placement::Arena {
        offset,
        bytes,
        rows: expr,
        width,
        dtype,
        ..
    }) = map.placements.get(root.0 as usize)
    else {
        return None;
    };
    let rows = expr.at(rows);
    let element = poem_compiler::arena::elem_bytes(*dtype);
    Some(Rect {
        offset: *offset,
        bytes: element.map_or(*bytes, |element| {
            rows.saturating_mul(*width).saturating_mul(element)
        }),
        room: *bytes,
        rows: u32::try_from(rows).unwrap_or(u32::MAX),
        width: u32::try_from(*width).unwrap_or(u32::MAX),
        dtype: *dtype,
    })
}

#[cfg(test)]
mod tests {
    use poem::Platform;
    use poem_compiler::{Budget, DeviceProfile, compile};
    use poem_ir::{Def, Ty};

    use super::*;

    const DEPLOYMENT: &str = "qwen35(size=d0p8b)-bf16-kv-bf16";

    fn compiled() -> (poem_ir::Trace, poem_compiler::CompiledModel) {
        let trace = poem_compiler::catalog::deployment(DEPLOYMENT)
            .expect("the catalog ships the smoke's deployment")
            .trace(Platform::Cuda);
        let compiled = compile(&trace, &Budget::new(4, 64), &DeviceProfile::default())
            .expect("the smoke's deployment bakes");
        (trace, compiled)
    }

    /// A value's room is its own placement at every rung, lies inside the
    /// rung's carve, holds what a fire of the rung's rows takes, and no value
    /// live beside it reaches into it: a view bound at its room confines a
    /// kernel to the value's own bytes.
    #[test]
    fn a_room_is_the_value_s_own_placement_and_no_co_live_value_s() {
        let trace = poem_compiler::catalog::deployment(DEPLOYMENT)
            .expect("the catalog ships the smoke's deployment")
            .trace(Platform::Cuda);
        let budget = Budget::new(512, 8192);
        let budgets = poem_compiler::Budgets::of(budget.clone());
        let compiled =
            compile(&trace, &budget, &DeviceProfile::default()).expect("the deployment bakes");
        for tokens in [256, 1024, 4096] {
            let map = poem_compiler::arena_rung(&trace, &budgets, &compiled, tokens)
                .expect("the rung carves");
            assert!(map.clashes(&compiled.concurrency).is_empty());
            for (at, rect) in rects(&map, u64::from(tokens), u64::from(tokens))
                .iter()
                .enumerate()
            {
                let Some(rect) = rect else { continue };
                let root = map.root(ValueId(at as u32));
                let Some(Placement::Arena { offset, bytes, .. }) =
                    map.placements.get(root.0 as usize)
                else {
                    panic!("value {at} has a rectangle and no arena placement");
                };
                assert_eq!((rect.offset, rect.room), (*offset, *bytes));
                // Inside the rung's carve: below it, the span is lent to state
                // while the rung serves.
                assert!(rect.offset + rect.room <= map.bytes);
                assert!(
                    rect.bytes <= rect.room,
                    "value {at}: a fire of the rung's rows takes {} bytes of a room of {}",
                    rect.bytes,
                    rect.room
                );
            }
        }
    }

    fn rects(map: &ArenaMap, tokens: u64, lanes: u64) -> Vec<Option<Rect>> {
        (0..map.placements.len())
            .map(|at| {
                rect(
                    map,
                    ValueId(at as u32),
                    poem_compiler::FireRows::text_only(tokens, lanes),
                )
            })
            .collect()
    }

    #[test]
    fn arena_every_case() {
        every_op_output_resolves_and_nothing_else_does();
    }

    fn every_op_output_resolves_and_nothing_else_does() {
        let (trace, compiled) = compiled();
        let slots = rects(&compiled.arena, 13, 2);

        assert_eq!(slots.len(), trace.values.len(), "one row per trace value");
        for (at, decl) in trace.values.iter().enumerate() {
            let bound = slots[at].is_some();
            match &decl.def {
                Def::Op(_) | Def::Merge(_) => {
                    // A host struct, or a capturing lane's row (its reading
                    // program's guest region holds it), is no arena slot.
                    let host = match &decl.ty {
                        Ty::Struct(_) => true,
                        Ty::Tensor { shape, .. } => shape.first() == Some(&poem_ir::Dim::Capturing),
                    };
                    assert_eq!(
                        bound,
                        !host,
                        "value {at} defines {:?} and the table {} it",
                        decl.ty,
                        if bound { "binds" } else { "leaves" }
                    );
                }
                Def::Input(_) | Def::Weight(_) | Def::Bank(_) | Def::Cache(_) => {
                    assert!(!bound, "value {at} is not the arena's to bind");
                }
            }
        }
    }
}
