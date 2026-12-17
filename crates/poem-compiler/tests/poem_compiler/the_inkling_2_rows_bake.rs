//! Inkling 2 Mini and its miniature trace on every platform: each layer's
//! keys and values a pass (the loop's layers three), a short conv's state a
//! pass on each of its four convs, the full-attention layers' key and value
//! convs reading a row's own taps, and every attention its row's sinks.

use poem::{Attn, Operation, Platform, Trace};
use poem_ir::Ssm;

const FULL: &str = "inkling2(size=mini)-bf16-kv-bf16";
const MINI: &str = "inkling2(experts=16,layers=12,size=mini)-bf16-kv-bf16";
const MINI_WHOLE: &str = "inkling2(experts=16,size=mini)-bf16-kv-bf16";
const MLX: &str = "inkling2(size=mini)-u4g64-kv-bf16";

fn trace(deployment: &str, platform: Platform) -> Trace {
    poem_compiler::catalog::deployment(deployment)
        .unwrap_or_else(|| panic!("this build ships no `{deployment}`"))
        .trace(platform)
}

/// (kv caches, conv states, convs reading a row's own taps, row sinks).
fn census(t: &Trace) -> (usize, usize, usize, usize) {
    let (mut kv, mut convs, mut own, mut sinks) = (0, 0, 0, 0);
    for (i, node) in t.nodes.iter().enumerate() {
        match &node.op {
            Operation::Attn(Attn::KvAppend { .. }) => kv += 1,
            Operation::Ssm(Ssm::CausalConv1d {
                epilogue: poem_ir::ConvOut::Residual,
                coeff,
                ..
            }) => {
                convs += 1;
                own += usize::from(coeff.is_some());
            }
            _ => {}
        }
        if let Some((_, m)) = poem_ir::decode_sink_prefix(&t.nodes[i..]) {
            sinks += usize::from(!matches!(
                t.values[m.sink.0 as usize].def,
                poem::Def::Weight(_)
            ));
        }
    }
    (kv, convs, own, sinks)
}

#[test]
fn the_inkling_2_rows_trace_their_passes() {
    // 24 layers, the 12 of the loop three times: 48 applications; the
    // miniature's 12, its 6 looped: 24. Full layers every sixth, each with
    // two convs of a row's own taps.
    for (deployment, runs, full_runs) in [
        (FULL, 48, 8),
        (MINI, 24, 4),
        (MINI_WHOLE, 48, 8),
        (MLX, 48, 8),
    ] {
        for platform in [Platform::Cuda, Platform::Metal] {
            let t = trace(deployment, platform);
            assert_eq!(
                census(&t),
                (runs, 4 * runs, 2 * full_runs, runs),
                "`{deployment}` on {platform:?}"
            );
        }
    }
}
