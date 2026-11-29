//! The `kernel.ssm.gdn_out_bf16` rewrite: a chunked gated delta walk whose only
//! reader is a gated norm (the gate not its own output, no output holding it)
//! lands that output in bf16. Every other walk keeps f32.

use poem_ir::{Dtype, Operands, Operation, Ssm, Trace, Ty};

/// The rewrite, or the trace as it was when `on` says no; asked only of a
/// trace with a chunked walk, so a model without one never reads it.
#[must_use]
pub fn gdn_out_bf16(mut trace: Trace, on: impl FnOnce() -> bool) -> Trace {
    let walks = trace
        .nodes
        .iter()
        .any(|node| {
            matches!(node.op, Operation::Ssm(Ssm::GatedDelta { .. }))
                && !poem_compiler::regime::is_step_arm(&trace, node)
        });
    if !walks || !on() {
        return trace;
    }
    let mut readers = vec![0u32; trace.values.len()];
    let mut normed = vec![false; trace.values.len()];
    let mut ins = Vec::new();
    for (i, node) in trace.nodes.iter().enumerate() {
        ins.clear();
        node.op.inputs(&mut ins);
        for v in &ins {
            readers[v.0 as usize] += 1;
        }
        if let Some((_, m)) = poem_ir::decode_rmsnorm_gated_prefix(&trace.nodes[i..])
            && m.x != m.gate
        {
            normed[m.x.0 as usize] = true;
        }
    }
    let mut held = vec![false; trace.values.len()];
    for output in &trace.outputs {
        for v in output.values() {
            held[v.0 as usize] = true;
        }
    }
    let narrow: Vec<usize> = trace
        .nodes
        .iter()
        .filter_map(|node| match &node.op {
            Operation::Ssm(Ssm::GatedDelta { y, .. })
                if !poem_compiler::regime::is_step_arm(&trace, node) =>
            {
                Some(y.0 as usize)
            }
            _ => None,
        })
        .filter(|&y| readers[y] == 1 && normed[y] && !held[y])
        .collect();
    for y in narrow {
        if let Ty::Tensor { dtype, .. } = &mut trace.values[y].ty
            && *dtype == Dtype::F32
        {
            *dtype = Dtype::Bf16;
        }
    }
    trace
}
