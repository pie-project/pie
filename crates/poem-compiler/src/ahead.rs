//! Values an engine may land before the node that writes them runs: one
//! launch then lands a node's output and a later node's with it, chosen as
//! the fire is encoded, with nodes between them that run after it. Where a
//! cover holds the nodes, its span says so of all it touches; these no cover
//! holds. The arena keeps their slots theirs from the launch on
//! ([`crate::arena`]), and the engine lands ahead no value not named here.

use poem_ir::{Gather, Linear, Node, NormAxis, NormWeight, Operation, Platform, Trace, ValueId};

/// Each value `trace`'s engine may land ahead of its node, and the first node
/// whose launch may: Metal's, whose register and tile products land
///
/// - the halves of a product's rows, where a split in two alone reads it;
/// - up to three products of one activation in turn, a split of one's heads
///   between them;
/// - the per-head norm right after another (a layer's keys after its
///   queries).
#[must_use]
pub fn lands_ahead(trace: &Trace) -> Vec<(ValueId, u32)> {
    if trace.platform != Platform::Metal {
        return Vec::new();
    }
    let readers = readers(trace);
    let mut ahead = Vec::new();
    for (from, node) in trace.nodes.iter().enumerate() {
        let at = from as u32;
        if let Some((act, y)) = product(node) {
            if let [reader] = readers[y.0 as usize].as_slice()
                && let Operation::Gather(Gather::SplitCols { outs, .. }) =
                    &trace.nodes[*reader as usize].op
                && outs.len() == 2
            {
                ahead.extend(outs.iter().map(|&half| (half, at)));
            }
            let mut landed = vec![y];
            let mut parted = false;
            for next in &trace.nodes[from + 1..] {
                match (product(next), &next.op) {
                    (Some((same, y)), _) if same == act && landed.len() < 3 => landed.push(y),
                    (None, Operation::Gather(Gather::SplitHeads { x, .. }))
                        if !parted && landed.contains(x) =>
                    {
                        parted = true;
                    }
                    _ => break,
                }
            }
            ahead.extend(landed.into_iter().skip(1).map(|y| (y, at)));
        }
        if let Some((len, _)) = head_norm(&trace.nodes[from..])
            && let Some((_, y)) = head_norm(&trace.nodes[from + len..])
        {
            ahead.push((y, at));
        }
    }
    ahead
}

/// The nodes that read each value.
fn readers(trace: &Trace) -> Vec<Vec<u32>> {
    use poem_ir::Operands as _;
    let mut readers = vec![Vec::new(); trace.values.len()];
    let mut read = Vec::new();
    for (at, node) in trace.nodes.iter().enumerate() {
        read.clear();
        node.op.inputs(&mut read);
        read.sort_unstable_by_key(|v| v.0);
        read.dedup();
        for v in &read {
            readers[v.0 as usize].push(at as u32);
        }
    }
    readers
}

/// The activation and result of a product that is no logits head.
fn product(node: &Node) -> Option<(ValueId, ValueId)> {
    match &node.op {
        Operation::Linear(Linear::Matmul {
            act,
            y,
            logits: false,
            ..
        }) => Some((*act, *y)),
        _ => None,
    }
}

/// The length and result of the weighted per-head norm `nodes` begin with.
fn head_norm(nodes: &[Node]) -> Option<(usize, ValueId)> {
    let (len, norm) = poem_ir::decode_rmsnorm_ops_prefix(nodes)?;
    (matches!(norm.weight, NormWeight::PlusOne(_)) && matches!(norm.axis, NormAxis::Head(_)))
        .then_some((len, norm.y))
}
