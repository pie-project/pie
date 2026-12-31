//! A readout program (a lane reading every row of itself) runs its slice
//! through the covers a fire's walk offers: a head's bias add (phi-2) and a
//! final logit softcap (Gemma 2) are covers whose inner values the arena
//! seats nowhere, so running their nodes one by one read values no slot
//! holds. Over a dry device: nothing runs, every program is traced.

use backend_xla::Shell;

/// Whether `shell`'s trace holds a cover offering `symbol` over values
/// rowed by the fire's readouts: a node of a readout slice.
fn covers_a_readout(shell: &Shell, symbol: &str) -> bool {
    use poem_ir::Operands;
    let trace = shell.trace();
    let mut outs = Vec::new();
    trace.covers.iter().any(|cover| {
        cover
            .candidates
            .iter()
            .any(|c| c.call.as_ref().is_some_and(|call| call.symbol == symbol))
            && cover.span.clone().any(|j| {
                outs.clear();
                trace.nodes[j as usize].op.outputs(&mut outs);
                outs.iter().any(|v| {
                    matches!(
                        &trace.values[v.0 as usize].ty,
                        poem_ir::Ty::Tensor { shape, .. }
                            if shape.first() == Some(&poem_ir::Dim::Readouts)
                    )
                })
            })
    })
}

#[test]
fn a_cover_of_the_readout_runs_whole_in_the_readout_program() {
    for (name, symbol) in [
        ("phi2(layers=2)-bf16-kv-bf16", "fused.add_bias"),
        ("gemma2(layers=2)-bf16-kv-bf16", "fused.softcap"),
    ] {
        assert!(
            covers_a_readout(&crate::common::ladder(name), symbol),
            "{name}: no `{symbol}` cover over the readout rows, which this case is of"
        );
    }
}
