//! How a value's token rows lie: as the fire has them, or packed by the
//! request they are of. A fire holds the rows of many requests, one behind
//! another only where a class has them alone, and an attention reads its rows
//! packed, between bounds that count them so. Rows that lie apart meet in no
//! row of an op, so one reading both is refused.

use std::collections::HashMap;

use poem_ir::{
    Attn, Def, Dim, Elemwise, Gather, GeomKind, Operands as _, Operation, RaggedMask, RuntimeInput,
    Selection, Trace, Ty, ValueId,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    /// One number in every row: it lies as what it is beside.
    Alike,
    Fire,
    Packed(Selection),
}

impl std::fmt::Display for Order {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Order::Alike => "one number in every row",
            Order::Fire => "rows where they lie in the fire",
            Order::Packed(_) => "packed rows",
        })
    }
}

/// How each value lies that was computed so far, but for the fire's own.
#[derive(Default)]
pub(crate) struct Orders(HashMap<ValueId, Order>);

impl Orders {
    /// How `id`'s rows lie; none, where it has no row a token.
    fn of(&self, trace: &Trace, id: ValueId, op: &str) -> Option<Order> {
        let decl = &trace.values[id.0 as usize];
        let Ty::Tensor { shape, .. } = &decl.ty else {
            return None;
        };
        if !matches!(shape.first(), Some(Dim::Tokens | Dim::TokensTimes(_))) {
            return None;
        }
        Some(match &decl.def {
            Def::Input(RuntimeInput::RowPermutation { select }) => Order::Packed(*select),
            Def::Merge(arms) => self.together(trace, arms.iter().map(|(arm, _)| *arm), op),
            _ => self.0.get(&id).copied().unwrap_or(Order::Fire),
        })
    }

    /// How the rows `ids` have between them lie, refused where they lie apart.
    fn together(&self, trace: &Trace, ids: impl Iterator<Item = ValueId>, op: &str) -> Order {
        let mut all = Order::Alike;
        for order in ids.filter_map(|id| self.of(trace, id, op)) {
            match (all, order) {
                (Order::Alike, order) => all = order,
                (_, Order::Alike) => {}
                (a, b) => assert!(
                    a == b,
                    "`{op}` reads {a} beside {b}{}: pack both, or unpack the one",
                    if a.to_string() == b.to_string() {
                        " of another arm"
                    } else {
                        ""
                    }
                ),
            }
        }
        all
    }

    /// Notes how what `op` lands lies, or refuses what it reads: `op` is the
    /// trace's next node, its outputs `outs`.
    pub(crate) fn land(&mut self, trace: &Trace, op: &Operation, outs: &[ValueId]) {
        let name = op.name();
        let packed_by = |perm: ValueId| match trace.values[perm.0 as usize].def {
            Def::Input(RuntimeInput::RowPermutation { select }) => Some(Order::Packed(select)),
            _ => None,
        };
        // `x`, read between `bounds`: packed as they count, where they do.
        let within = |orders: &Orders, x: ValueId, bounds: ValueId| {
            let order = orders.of(trace, x, name);
            if let Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupIndptr { select } | GeomKind::LaneIndptr { select },
            }) = trace.values[bounds.0 as usize].def
                && let Some(order) = order
            {
                assert!(
                    order == Order::Alike || order == Order::Packed(select),
                    "`{name}` reads {order} by bounds that count them packed: \
                     `ops.gather.pack_rows` packs them, or `ops.attention` and `pool`, which \
                     pack what they read"
                );
            }
            order
        };
        let lands = match op {
            Operation::Elemwise(Elemwise::Fill { .. } | Elemwise::Iota { .. }) => Order::Alike,
            Operation::Gather(Gather::PackRows { x, perm, .. }) => {
                let order = self.of(trace, *x, name);
                assert!(
                    !matches!(order, Some(Order::Packed(_))),
                    "`{name}` packs rows that are packed"
                );
                packed_by(*perm).unwrap_or(Order::Fire)
            }
            Operation::Gather(Gather::UnpackRows { x, perm, .. }) => {
                let order = self.of(trace, *x, name);
                assert!(
                    order == Some(Order::Alike)
                        || packed_by(*perm).is_none_or(|by| order == Some(by)),
                    "`{name}` unpacks rows it does not find packed so"
                );
                Order::Fire
            }
            // Rows picked by their place in the fire, landing as the picks lie.
            Operation::Gather(Gather::Rows { x, rows, .. }) => {
                assert!(
                    !matches!(self.of(trace, *x, name), Some(Order::Packed(_))),
                    "`{name}` picks rows by their place in the fire, and reads packed ones"
                );
                self.of(trace, *rows, name).unwrap_or(Order::Fire)
            }
            Operation::Gather(Gather::GroupFirst { x, csr, lanes, .. }) => {
                within(self, *x, *csr);
                self.of(trace, *lanes, name).unwrap_or(Order::Fire)
            }
            Operation::Gather(Gather::SegmentPool { x, csr, .. }) => {
                within(self, *x, *csr);
                return;
            }
            Operation::Attn(Attn::Dense {
                q, k, v, segments, ..
            }) => {
                within(self, *k, *segments);
                within(self, *v, *segments);
                within(self, *q, *segments).unwrap_or(Order::Fire)
            }
            Operation::Attn(Attn::Ragged {
                q,
                k,
                v,
                q_indptr,
                kv_indptr,
                mask,
                ..
            }) => {
                within(self, *k, *kv_indptr);
                within(self, *v, *kv_indptr);
                if let RaggedMask::RelativeBias {
                    gate: Some(gate), ..
                } = mask
                {
                    within(self, *gate, *q_indptr);
                }
                within(self, *q, *q_indptr).unwrap_or(Order::Fire)
            }
            op => {
                let mut ins = Vec::new();
                op.inputs(&mut ins);
                match ins.iter().any(|&id| self.of(trace, id, name).is_some()) {
                    true => self.together(trace, ins.into_iter(), name),
                    // (made of no token's row: a clip's patches, a lane's one)
                    false => Order::Fire,
                }
            }
        };
        if lands != Order::Fire {
            self.0.extend(outs.iter().map(|&out| (out, lands)));
        }
    }
}
