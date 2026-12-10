//! Pure Common Subexpression Elimination (CSE) over `poem-ir::Trace`.
//!
//! Eliminates redundant pure ops (`Elemwise::{Binary, Unary, Select, Fill, Cast,
//! Iota, Peer, BitUnpack}`, `Gather::{Slice, Transpose, CodebookLut}`) that share
//! the exact same guard, inputs, op kind, and output type outside claimed Covers.

use std::collections::HashMap;

use poem_ir::{Def, Elemwise, Gather, Guard, Node, Operation, Trace, Ty, ValueId};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PureKey {
    Binary {
        guard: Guard,
        op: poem_ir::BinaryOp,
        x: ValueId,
        y: ValueId,
        ty: Ty,
    },
    Unary {
        guard: Guard,
        op: poem_ir::UnaryOp,
        x: ValueId,
        ty: Ty,
    },
    Select {
        guard: Guard,
        cond: ValueId,
        a: ValueId,
        b: ValueId,
        ty: Ty,
    },
    Fill {
        guard: Guard,
        like: ValueId,
        width: u32,
        bits: u32,
        ty: Ty,
    },
    Cast {
        guard: Guard,
        x: ValueId,
        ty: Ty,
    },
    Iota {
        guard: Guard,
        like: ValueId,
        width: u32,
        ty: Ty,
    },
    Peer {
        guard: Guard,
        x: ValueId,
        at: ValueId,
        ty: Ty,
    },
    BitUnpack {
        guard: Guard,
        x: ValueId,
        bits: u8,
        signed: bool,
        ty: Ty,
    },
    Slice {
        guard: Guard,
        x: ValueId,
        offset: u32,
        width: u32,
        ty: Ty,
    },
    CodebookLut {
        guard: Guard,
        indices: ValueId,
        table: ValueId,
        ty: Ty,
    },
}

fn pure_key(node: &Node, values: &[poem_ir::ValueDecl]) -> Option<(PureKey, ValueId)> {
    let g = node.guard.clone();
    match &node.op {
        Operation::Elemwise(Elemwise::Binary { x, y, op, z }) => Some((
            PureKey::Binary {
                guard: g,
                op: *op,
                x: *x,
                y: *y,
                ty: values[z.0 as usize].ty.clone(),
            },
            *z,
        )),
        Operation::Elemwise(Elemwise::Unary { x, op, y }) => Some((
            PureKey::Unary {
                guard: g,
                op: *op,
                x: *x,
                ty: values[y.0 as usize].ty.clone(),
            },
            *y,
        )),
        Operation::Elemwise(Elemwise::Select { cond, a, b, y }) => Some((
            PureKey::Select {
                guard: g,
                cond: *cond,
                a: *a,
                b: *b,
                ty: values[y.0 as usize].ty.clone(),
            },
            *y,
        )),
        Operation::Elemwise(Elemwise::Fill {
            like,
            width,
            value,
            y,
        }) => Some((
            PureKey::Fill {
                guard: g,
                like: *like,
                width: *width,
                bits: value.to_bits(),
                ty: values[y.0 as usize].ty.clone(),
            },
            *y,
        )),
        Operation::Elemwise(Elemwise::Cast { x, y }) => Some((
            PureKey::Cast {
                guard: g,
                x: *x,
                ty: values[y.0 as usize].ty.clone(),
            },
            *y,
        )),
        Operation::Elemwise(Elemwise::Iota { like, width, y }) => Some((
            PureKey::Iota {
                guard: g,
                like: *like,
                width: *width,
                ty: values[y.0 as usize].ty.clone(),
            },
            *y,
        )),
        Operation::Elemwise(Elemwise::Peer { x, at, y }) => Some((
            PureKey::Peer {
                guard: g,
                x: *x,
                at: *at,
                ty: values[y.0 as usize].ty.clone(),
            },
            *y,
        )),
        Operation::Elemwise(Elemwise::BitUnpack { x, bits, signed, y }) => Some((
            PureKey::BitUnpack {
                guard: g,
                x: *x,
                bits: *bits,
                signed: *signed,
                ty: values[y.0 as usize].ty.clone(),
            },
            *y,
        )),
        Operation::Gather(Gather::Slice {
            x,
            offset,
            width,
            y,
        }) => Some((
            PureKey::Slice {
                guard: g,
                x: *x,
                offset: *offset,
                width: *width,
                ty: values[y.0 as usize].ty.clone(),
            },
            *y,
        )),
        Operation::Gather(Gather::CodebookLut { indices, table, y }) => Some((
            PureKey::CodebookLut {
                guard: g,
                indices: *indices,
                table: *table,
                ty: values[y.0 as usize].ty.clone(),
            },
            *y,
        )),
        _ => None,
    }
}

/// Runs pure CSE on `trace`, rewriting duplicate pure expressions outside
/// existing `Covers` to their first canonical definition. Returns the count of
/// deduplicated nodes.
pub fn pure_cse(trace: &mut Trace) -> usize {
    let cover_of = poem_ir::cover::cover_of_node(&trace.covers, trace.nodes.len());
    let mut table: HashMap<PureKey, ValueId> = HashMap::new();
    let mut alias: HashMap<ValueId, ValueId> = HashMap::new();
    let mut dead = vec![false; trace.nodes.len()];

    for (idx, node) in trace.nodes.iter_mut().enumerate() {
        // Rewrite any inputs that were previously deduplicated.
        if !alias.is_empty() {
            let mut outs = Vec::new();
            poem_ir::Operands::outputs(&node.op, &mut outs);
            node.op = crate::tree::remap(&node.op, &|id| {
                if outs.contains(&id) {
                    id
                } else {
                    alias.get(&id).copied().unwrap_or(id)
                }
            });
        }
        // Preserve spans already claimed by a backend Cover.
        if cover_of[idx].is_some() {
            continue;
        }
        if let Some((key, out)) = pure_key(node, &trace.values) {
            if let Some(&prev) = table.get(&key) {
                alias.insert(out, prev);
                dead[idx] = true;
            } else {
                table.insert(key, out);
            }
        }
    }

    if alias.is_empty() {
        return 0;
    }

    for output in &mut trace.outputs {
        for v in output.values_mut() {
            if let Some(&canon) = alias.get(v) {
                *v = canon;
            }
        }
    }

    // Compact dead nodes and remap Cover / CoverHint / Def::Op indices.
    let mut remap = vec![0u32; trace.nodes.len() + 1];
    let mut next = 0u32;
    let mut kept = Vec::with_capacity(trace.nodes.len());
    let old_nodes = std::mem::take(&mut trace.nodes);
    for (i, node) in old_nodes.into_iter().enumerate() {
        remap[i] = next;
        if !dead[i] {
            kept.push(node);
            next += 1;
        }
    }
    remap[dead.len()] = next;
    let removed = dead.len() - kept.len();
    trace.nodes = kept;

    for v in &mut trace.values {
        if let Def::Op(at) = &mut v.def {
            let old = *at as usize;
            if old < dead.len() && !dead[old] {
                *at = remap[old];
            }
        }
    }
    for cover in &mut trace.covers {
        cover.span = remap[cover.span.start as usize]..remap[cover.span.end as usize];
    }
    for hint in &mut trace.cover_hints {
        hint.nodes = remap[hint.nodes.start as usize]..remap[hint.nodes.end as usize];
    }
    removed
}
