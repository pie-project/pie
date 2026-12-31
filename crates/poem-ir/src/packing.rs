//! Which values a selection's packing tables make: its group bounds, its
//! lanes' bounds in packing order, its group of each lane, the page
//! indices, and every lane-led value made of them alone, however deep (a
//! group's bounds cast, scaled and cast back to a coarser grid, the least
//! of two such, their sum).
//!
//! These are indexed by group, or by the selection's own lanes in packing
//! order, never by the fire's lanes: a backend's class window, whose lane
//! offset slices every other lane-led value, leaves them whole
//! ([`packing_rowed`]).

use crate::operands::Operands;
use crate::ops::{Gather, Operation};
use crate::trace::Trace;
use crate::value::{Def, Dim, GeomKind, RuntimeInput, Ty, ValueId};

/// Per value of `trace`: whether it is a packing table, or a lane-led value
/// every non-weight, non-constant operand of whose op (or every arm of
/// whose merge) is one. One forward pass, to its fixed point, so a merge
/// reading a value declared after it is settled too.
#[must_use]
pub fn packing_rowed(trace: &Trace) -> Vec<bool> {
    let lead = |v: ValueId| match &trace.values.get(v.0 as usize)?.ty {
        Ty::Tensor { shape, .. } => shape.first().copied(),
        Ty::Struct(_) => None,
    };
    let lane_led = |v: ValueId| matches!(lead(v), Some(Dim::Lanes | Dim::LanesPlus(_)));
    let mut rowed: Vec<bool> = (trace.values.iter())
        .map(|decl| {
            matches!(
                decl.def,
                Def::Input(RuntimeInput::Geometry {
                    kind: GeomKind::Indices
                        | GeomKind::GroupOfLane
                        | GeomKind::GroupIndptr { .. }
                        | GeomKind::GroupIndptrAt { .. }
                        | GeomKind::LaneIndptr { .. },
                })
            )
        })
        .collect();
    let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
    loop {
        let mut grew = false;
        for node in &trace.nodes {
            inputs.clear();
            outputs.clear();
            node.op.inputs(&mut inputs);
            node.op.outputs(&mut outputs);
            let mut tables = false;
            let mut other = false;
            for &v in &inputs {
                if matches!(
                    trace.values.get(v.0 as usize).map(|decl| &decl.def),
                    Some(Def::Weight(_) | Def::Bank(_))
                ) {
                    continue;
                }
                match lead(v) {
                    Some(Dim::Const(_)) | None => {}
                    _ if lane_led(v) && rowed[v.0 as usize] => tables = true,
                    _ => other = true,
                }
            }
            if !tables || other {
                continue;
            }
            for &v in &outputs {
                let at = v.0 as usize;
                if !inputs.contains(&v) && lane_led(v) && !rowed[at] {
                    rowed[at] = true;
                    grew = true;
                }
            }
        }
        for (at, decl) in trace.values.iter().enumerate() {
            if let Def::Merge(arms) = &decl.def
                && !rowed[at]
                && lane_led(ValueId(at as u32))
                && !arms.is_empty()
                && arms.iter().all(|(arm, _)| rowed[arm.0 as usize])
            {
                rowed[at] = true;
                grew = true;
            }
        }
        if !grew {
            return rowed;
        }
    }
}

/// Per value of `trace`: whether it is declared over tokens
/// (`Dim::Tokens`, `Dim::TokensTimes(k)`) and made of rows read out alone (a
/// mixture of experts inside a draft head), so that its rows are the rows
/// read out, `k` of them each.
#[must_use]
pub fn readout_rowed(trace: &Trace) -> Vec<bool> {
    let lead = |v: ValueId| match &trace.values.get(v.0 as usize)?.ty {
        Ty::Tensor { shape, .. } => shape.first().copied(),
        Ty::Struct(_) => None,
    };
    let mut rowed = vec![false; trace.values.len()];
    let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
    for node in &trace.nodes {
        inputs.clear();
        outputs.clear();
        node.op.inputs(&mut inputs);
        node.op.outputs(&mut outputs);
        let (mut readouts, mut other) = (false, false);
        for &v in &inputs {
            if matches!(trace.values[v.0 as usize].def, Def::Weight(_)) {
                continue;
            }
            match lead(v) {
                Some(Dim::Readouts) => readouts = true,
                Some(Dim::Tokens | Dim::TokensTimes(_)) if rowed[v.0 as usize] => readouts = true,
                Some(Dim::Const(_)) | None => {}
                Some(_) => other = true,
            }
        }
        if !readouts || other {
            continue;
        }
        for &v in &outputs {
            if !inputs.contains(&v) && matches!(lead(v), Some(Dim::Tokens | Dim::TokensTimes(_))) {
                rowed[v.0 as usize] = true;
            }
        }
    }
    rowed
}

/// Whether `op` reads a token's row beside a row read out, as one row
/// (`rowed`: [`readout_rowed`]'s): it takes a lane's rows to be the ones it
/// reads out. A gather by row is what reads them out, and pairs none.
#[must_use]
pub fn pairs_readouts(trace: &Trace, rowed: &[bool], op: &Operation) -> bool {
    if matches!(op, Operation::Gather(Gather::Rows { .. })) {
        return false;
    }
    let mut inputs = Vec::new();
    op.inputs(&mut inputs);
    let (mut tokens, mut readouts) = (false, false);
    for v in inputs {
        let at = v.0 as usize;
        let Ty::Tensor { shape, .. } = &trace.values[at].ty else {
            continue;
        };
        match shape.first() {
            Some(Dim::Readouts) => readouts = true,
            Some(Dim::Tokens | Dim::TokensTimes(_)) if rowed[at] => readouts = true,
            Some(Dim::Tokens | Dim::TokensTimes(_)) => tokens = true,
            _ => {}
        }
    }
    tokens && readouts
}

#[cfg(test)]
mod tests {
    use super::packing_rowed;
    use crate::guard::Guard;
    use crate::ops::Elemwise;
    use crate::ops::elemwise::BinaryOp;
    use crate::trace::{Node, Platform, Trace};
    use crate::value::{
        Def, Dim, Dtype, GeomKind, RuntimeInput, Selection, Ty, ValueDecl, ValueId,
    };

    fn decl(def: Def, lead: Dim, dtype: Dtype) -> ValueDecl {
        ValueDecl {
            def,
            ty: Ty::Tensor {
                shape: vec![lead],
                dtype,
            },
        }
    }

    fn bounds() -> ValueDecl {
        decl(
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupIndptr {
                    select: Selection::ALL,
                },
            }),
            Dim::LanesPlus(1),
            Dtype::I32,
        )
    }

    fn cast(x: u32, y: u32) -> Node {
        Node {
            op: Elemwise::Cast {
                x: ValueId(x),
                y: ValueId(y),
            }
            .into(),
            guard: Guard::Always,
        }
    }

    fn binary(x: u32, y: u32, op: BinaryOp, z: u32) -> Node {
        Node {
            op: Elemwise::Binary {
                x: ValueId(x),
                y: ValueId(y),
                op,
                z: ValueId(z),
            }
            .into(),
            guard: Guard::Always,
        }
    }

    fn trace(values: Vec<ValueDecl>, nodes: Vec<Node>) -> Trace {
        Trace {
            name: "packing".into(),
            platform: Platform::Cuda,
            params: vec![],
            caches: vec![],
            values,
            nodes,
            outputs: vec![],
            drafter: None,
            facts: crate::Facts::default(),
            inputs: vec![],
            covers: vec![],
            banks: vec![],
            ragged_axes: vec![],
            drafting: Default::default(),
            token_rows: Vec::new(),
            patches: None,
        }
    }

    // Each value an op makes after the bounds, at value `1 + n` of node `n`.
    fn op(n: u32, lead: Dim) -> ValueDecl {
        decl(Def::Op(n), lead, Dtype::F32)
    }

    #[test]
    fn packing_rowed_every_case() {
        a_chain_of_any_depth_made_of_the_bounds_is_packing_rowed();
        the_least_of_two_tables_made_of_the_bounds_is_packing_rowed();
        a_value_reading_the_fire_s_rows_beside_the_bounds_is_not();
        a_lane_led_input_that_is_no_packing_table_is_not();
        a_merge_of_arms_made_of_the_bounds_is_packing_rowed();
    }

    // Forty casts deep, past any fixed horizon.
    fn a_chain_of_any_depth_made_of_the_bounds_is_packing_rowed() {
        let mut values = vec![bounds()];
        let mut nodes = Vec::new();
        for n in 0..40 {
            values.push(op(n, Dim::LanesPlus(1)));
            nodes.push(cast(n, n + 1));
        }
        let rowed = packing_rowed(&trace(values, nodes));
        assert!(rowed.iter().all(|&r| r), "{rowed:?}");
    }

    fn the_least_of_two_tables_made_of_the_bounds_is_packing_rowed() {
        // 0 bounds; 1 = cast 0; 2 a constant; 3 = 1 * 2; 4 = min(1, 3);
        // 5 = 4 + 3.
        let values = vec![
            bounds(),
            op(0, Dim::LanesPlus(1)),
            decl(Def::Weight(0), Dim::Const(1), Dtype::F32),
            op(1, Dim::LanesPlus(1)),
            op(2, Dim::LanesPlus(1)),
            op(3, Dim::LanesPlus(1)),
        ];
        let nodes = vec![
            cast(0, 1),
            binary(1, 2, BinaryOp::Mul, 3),
            binary(1, 3, BinaryOp::Min, 4),
            binary(4, 3, BinaryOp::Add, 5),
        ];
        assert_eq!(
            packing_rowed(&trace(values, nodes)),
            vec![true, true, false, true, true, true]
        );
    }

    fn a_value_reading_the_fire_s_rows_beside_the_bounds_is_not() {
        // 0 bounds; 1 the fire's tokens; 2 = 0 + 1; 3 = cast 2.
        let values = vec![
            bounds(),
            decl(Def::Input(RuntimeInput::Tokens), Dim::Tokens, Dtype::I32),
            op(0, Dim::LanesPlus(1)),
            op(1, Dim::LanesPlus(1)),
        ];
        let nodes = vec![binary(0, 1, BinaryOp::Add, 2), cast(2, 3)];
        assert_eq!(
            packing_rowed(&trace(values, nodes)),
            vec![true, false, false, false]
        );
    }

    fn a_lane_led_input_that_is_no_packing_table_is_not() {
        // 0 the kv indptr, indexed by the fire's lanes; 1 = cast 0.
        let values = vec![
            decl(
                Def::Input(RuntimeInput::Geometry {
                    kind: GeomKind::Indptr,
                }),
                Dim::LanesPlus(1),
                Dtype::I32,
            ),
            op(0, Dim::LanesPlus(1)),
        ];
        assert_eq!(
            packing_rowed(&trace(values, vec![cast(0, 1)])),
            vec![false, false]
        );
    }

    fn a_merge_of_arms_made_of_the_bounds_is_packing_rowed() {
        // 0 bounds; 1 the merge of 2 and 3, declared before them; 2 = cast 0;
        // 3 = cast 2.
        let values = vec![
            bounds(),
            decl(
                Def::Merge(vec![
                    (ValueId(2), Guard::Fact(0)),
                    (ValueId(3), !Guard::Fact(0)),
                ]),
                Dim::LanesPlus(1),
                Dtype::F32,
            ),
            op(0, Dim::LanesPlus(1)),
            op(1, Dim::LanesPlus(1)),
        ];
        let nodes = vec![cast(0, 2), cast(2, 3)];
        assert_eq!(packing_rowed(&trace(values, nodes)), vec![true; 4]);
    }
}
