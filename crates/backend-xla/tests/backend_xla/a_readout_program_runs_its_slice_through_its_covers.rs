//! A readout program (a lane reading every row of itself) runs its slice
//! through the covers a fire's walk offers: a head's bias add (phi-2) and a
//! final logit softcap (Gemma 2) are covers whose inner values the arena
//! seats nowhere, so running their nodes one by one read values no slot
//! holds. Over a dry device: nothing runs, every program is traced.

use std::path::Path;

use backend_xla::{Boot, DeviceBoot, Shell};
use poem::Platform;
use poem_compiler::Budget;

const PAGE: u32 = 16;
const CONTEXT: u32 = 256;
const SLOTS: u32 = 2;

fn shell(name: &str) -> Shell {
    let deployment = poem_compiler::catalog::deployment(name).expect("the deployment is listed");
    let trace = deployment.trace(Platform::Xla);
    let paging =
        backend_xla::store::kv::Paging::of(PAGE, CONTEXT, SLOTS, u64::from(SLOTS * CONTEXT / PAGE))
            .expect("the paging lays out");
    let kv_budget = backend_xla::store::pool_demand(&trace, paging).expect("the pools size");
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    Shell::load_dry(
        Boot {
            trace,
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: Budget {
                max_lanes: 2,
                max_tokens: 32,
                buckets: Vec::new(),
                max_adapters: 0,
                readouts_per_lane: poem_compiler::arena::READOUTS_PER_LANE,
                lane_readouts: 0,
            },
            patches: None,
            page_size: PAGE,
            context: CONTEXT,
            slots: SLOTS,
            kv_budget: Some(kv_budget),
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: None,
        },
        None,
        false,
    )
    .expect("the dry shell loads")
}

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

fn lays_its_readouts(name: &str, symbol: &str) {
    let mut shell = shell(name);
    assert!(
        covers_a_readout(&shell, symbol),
        "{name}: no `{symbol}` cover over the readout rows, which this case is of"
    );
    shell
        .prewarm()
        .expect("the ladder and its readout programs lay");
}

#[test]
fn a_head_s_bias_add_cover_runs_whole_in_the_readout_program() {
    lays_its_readouts("phi2(layers=2)-bf16-kv-bf16", "fused.add_bias");
}

#[test]
fn a_final_softcap_cover_runs_whole_in_the_readout_program() {
    lays_its_readouts("gemma2(layers=2)-bf16-kv-bf16", "fused.softcap");
}
