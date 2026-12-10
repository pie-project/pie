use poem_ir::{BoundAttr, Extern, ExternOp, Ty, ValueId};

use super::*;

/// Emits a Tier-2 [`Operation::Extern`] node carrying `symbol`, `ins`,
/// output types `out_tys`, named scalar `attrs`, and optional `(out_idx, in_idx)`
/// in-place alias pairs.
pub fn call(
    symbol: impl Into<String>,
    ins: &[&Value],
    extra_ids: &[ValueId],
    out_tys: &[Ty],
    attrs: Vec<(String, BoundAttr)>,
    alias_indices: &[(usize, usize)],
) -> Vec<Value> {
    let first = ins
        .first()
        .expect("`ops::extern_op::call` requires at least one tensor input value");
    let r = first.rec();
    let mut in_ids: Vec<ValueId> = ins.iter().map(|v| v.id()).collect();
    in_ids.extend_from_slice(extra_ids);
    let outs: Vec<Value> = out_tys.iter().cloned().map(|ty| r.fresh(ty)).collect();
    let out_ids: Vec<ValueId> = outs.iter().map(Value::id).collect();
    let aliases: Vec<(ValueId, ValueId)> = alias_indices
        .iter()
        .filter_map(|&(oi, ii)| Some((*out_ids.get(oi)?, *in_ids.get(ii)?)))
        .collect();
    r.push(
        Extern::Call(ExternOp {
            symbol: symbol.into(),
            ins: in_ids,
            outs: out_ids,
            attrs,
            aliases,
        }),
        ins,
    );
    outs
}
