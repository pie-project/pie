//! Under expert parallelism every MoE layer's routed experts sit between a
//! dispatch and a combine, and nothing else changes: the trace each rank runs
//! is the one-rank trace with those two collectives around the experts, the
//! experts reading the received rows and their local slots, and each bank
//! holding the rank's slots.

use poem::Platform;
use poem_ir::{Collective, Def, Dim, Linear, Operands, Operation, Trace, Ty};

/// The formats each program is swept at.
const TARGETS: &[(poem_ir::Dtype, poem_ir::Dtype)] = &[
    (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16),
    (poem_ir::Dtype::U4g64, poem_ir::Dtype::Bf16),
];

/// A split, a part and each kind of drafter, each on a small program that
/// has it.
const PROGRAM_ROWS: &[&str] = &[
    "qwen35(size=d9b)-u4g64-kv-bf16-tp2",
    "qwen35(size=d9b)-vision-u4g64-kv-bf16",
    "qwen35(drafter=mtp,size=d9b)-mtp-u4g64-kv-bf16",
    "qwen35(drafter=dflash,size=d9b)-dflash-u4g64-kv-bf16",
    "qwen35(drafter=eagle,size=d0p8b)-eagle-u4g64-kv-bf16",
    "qwen36_35b_a3b(drafter=dflash2)-dflash2-u4g64-kv-bf16",
    "qwen38_27b(drafter=dspark)-dspark-u4g64-kv-bf16",
];

/// Rows of three routed forms: plain selects (qwen3), a quantized down bank
/// with a bias sum after (gpt-oss) and route weights the experts read
/// (deepseek v4).
const ROWS: [&str; 3] = [
    "qwen3-30b-a3b-2507-bf16-kv-bf16",
    "gpt_oss_120b-bf16-mxfp4-kv-bf16@experts=mxfp4",
    "deepseek_v4_flash-fp8b128a8-mxfp4a8-kv-bf16@proj=fp8b128a8,experts=mxfp4a8",
];

const EP: u32 = 4;

fn rows(trace: &Trace, v: poem_ir::ValueId) -> Dim {
    match &trace.values[v.0 as usize].ty {
        Ty::Tensor { shape, .. } => shape[0],
        Ty::Struct(_) => panic!("value {} is a struct", v.0),
    }
}

#[test]
fn an_expert_parallel_rank_dispatches_its_tokens_to_the_experts() {
    for row in ROWS {
        let whole = poem_compiler::testing::deployment(row).trace(Platform::Cuda);
        let trace = poem_compiler::testing::deployment(&poem_compiler::testing::with(
            row,
            &format!("-ep{EP}"),
        ))
        .try_trace(Platform::Cuda)
        .unwrap_or_else(|why| panic!("`{row}-ep{EP}` lowers: {why}"));
        poem_ir::check::check(&trace).unwrap_or_else(|faults| panic!("`{row}-ep{EP}`: {faults:?}"));

        let routes = whole
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Operation::Linear(Linear::MoeRoute { .. })))
            .count();
        let (mut dispatches, mut combines) = (0, 0);
        for (at, node) in trace.nodes.iter().enumerate() {
            match &node.op {
                Operation::Collective(Collective::Dispatch {
                    rows: received,
                    local,
                    experts,
                    slots,
                    top_k,
                    layer,
                    ..
                }) => {
                    assert!(
                        *layer <= dispatches,
                        "`{row}`: layers are numbered in order"
                    );
                    dispatches += 1;
                    assert_eq!(*slots, experts.div_ceil(EP), "`{row}`: a rank's slots");
                    assert_eq!(rows(&trace, *received), Dim::TokensTimes(EP));
                    // Every select after the dispatch reads its local slots
                    // and the received rows' routes.
                    let reads_local = trace.nodes[at..].iter().any(|n| {
                        matches!(&n.op, Operation::Linear(Linear::IndexedMatmul { routes, y, .. })
                            if routes == local && rows(&trace, *y) == Dim::TokensTimes(EP * top_k))
                    });
                    assert!(
                        reads_local,
                        "`{row}`: layer {layer}'s selects read its local slots"
                    );
                }
                Operation::Collective(Collective::Combine { routed, top_k, .. }) => {
                    combines += 1;
                    assert_eq!(rows(&trace, *routed), Dim::TokensTimes(*top_k));
                }
                Operation::Linear(Linear::IndexedMatmul { bank, .. }) => {
                    if matches!(trace.values[bank.0 as usize].def, Def::Bank(_)) {
                        continue;
                    }
                    let Def::Weight(p) = trace.values[bank.0 as usize].def else {
                        panic!("`{row}`: a bank is a weight");
                    };
                    let param = &trace.params[p as usize];
                    let slots = param.experts.unwrap_or_else(|| {
                        panic!(
                            "`{row}`: `{}` is a routed bank the ranks spread",
                            param.name
                        )
                    });
                    assert_eq!(param.shape[0], u64::from(slots.slots), "`{}`", param.name);
                }
                _ => {}
            }
        }
        assert_eq!(
            dispatches as usize, routes,
            "`{row}`: every MoE layer dispatches"
        );
        assert!(
            combines >= dispatches,
            "`{row}`: every dispatch is combined"
        );

        // Outside the experts the rank runs what one rank ran.
        let kinds = |t: &Trace| -> Vec<&'static str> {
            t.nodes
                .iter()
                .filter(|n| !matches!(n.op, Operation::Collective(_)))
                .map(|n| n.op.name())
                .collect()
        };
        assert_eq!(
            kinds(&trace),
            kinds(&whole),
            "`{row}`: the same ops in the same order"
        );
        assert_eq!(trace.outputs.len(), whole.outputs.len());
    }
}

/// One rank is the trace as written.
#[test]
fn one_expert_rank_is_the_trace_as_written() {
    let row = poem_compiler::testing::deployment(ROWS[0]);
    let trace = row.trace(Platform::Cuda);
    assert_eq!(
        poem_compiler::expert::lower(trace.clone(), 1, 0).unwrap(),
        trace
    );
}

/// A trace with no routed experts runs as written on every rank.
#[test]
fn a_dense_trace_dispatches_nothing() {
    let row =
        poem_compiler::catalog::deployment("qwen35(size=d0p8b)-bf16-kv-bf16").expect("listed");
    let trace = row.trace(Platform::Cuda);
    assert_eq!(
        poem_compiler::expert::lower(trace.clone(), EP, 0).unwrap(),
        trace
    );
}

/// Every listed MoE row lowers, each MoE layer between a dispatch and a
/// combine, and the rank's trace checks.
#[test]
fn every_moe_row_dispatches_every_layer() {
    every_moe_row_dispatches_every_layer_over(
        poem_compiler::catalog::deployment_sample()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(PROGRAM_ROWS)),
    );
}

/// [`every_moe_row_dispatches_every_layer`] over every deployment, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn every_moe_row_dispatches_every_layer_every_row() {
    every_moe_row_dispatches_every_layer_over(
        poem_compiler::catalog::deployments()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(PROGRAM_ROWS)),
    );
}

fn every_moe_row_dispatches_every_layer_over(
    rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
) {
    let mut moe = 0;
    for row in rows {
        let Ok(whole) = row.try_trace(Platform::Cuda) else {
            continue;
        };
        let routes = whole
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Operation::Linear(Linear::MoeRoute { .. })))
            .count();
        if routes == 0 {
            continue;
        }
        moe += 1;
        let trace = poem_compiler::expert::lower(whole, EP, 1)
            .unwrap_or_else(|why| panic!("`{}` lowers: {why}", row.name));
        poem_ir::check::check(&trace).unwrap_or_else(|faults| panic!("`{}`: {faults:?}", row.name));
        let dispatches = trace
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Operation::Collective(Collective::Dispatch { .. })))
            .count();
        assert_eq!(
            dispatches, routes,
            "`{}`: every MoE layer dispatches",
            row.name
        );
        // A bank's planes hold the rank's slots with it.
        for param in &trace.params {
            let Some(bank) = trace.params.iter().find(|b| {
                b.experts.is_some()
                    && param
                        .name
                        .strip_prefix(b.name.as_str())
                        .is_some_and(|r| r.starts_with('.'))
            }) else {
                continue;
            };
            let cut = bank.experts.unwrap();
            if param.shape.first() == Some(&u64::from(cut.slots)) || param.experts.is_some() {
                assert_eq!(param.experts, Some(cut), "`{}`: `{}`", row.name, param.name);
            }
        }
    }
    assert!(moe > 0, "the catalog lists MoE rows");
}

#[test]
fn lower_ep_before_shard_tp_propagates_ep_collectives_cleanly() {
    let catalog = poem_compiler::catalog::repository();
    let whole = catalog
        .deployment("qwen3-30b-a3b-2507-bf16-kv-bf16")
        .expect("qwen3 MoE deployment listed")
        .trace(Platform::Cuda);
    let ep_trace = poem_compiler::expert::lower(whole, 2, 0).expect("lower_ep(2) succeeds");
    let ep_tp_trace = poem_compiler::shard::shard(ep_trace, 2)
        .expect("shard_tp(2) propagates pre-existing expert-exchange collectives");
    poem_ir::check::check(&ep_tp_trace)
        .unwrap_or_else(|faults| panic!("ep->tp trace checks: {faults:?}"));

    let has_ep_dispatch = ep_tp_trace
        .nodes
        .iter()
        .any(|n| matches!(n.op, Operation::Collective(Collective::Dispatch { .. })));
    let has_ep_combine = ep_tp_trace
        .nodes
        .iter()
        .any(|n| matches!(n.op, Operation::Collective(Collective::Combine { .. })));
    let has_tp_allreduce = ep_tp_trace
        .nodes
        .iter()
        .any(|n| matches!(n.op, Operation::Collective(Collective::AllReduce { .. })));
    assert!(has_ep_dispatch, "EP dispatch preserved after TP sharding");
    assert!(has_ep_combine, "EP combine preserved after TP sharding");
    assert!(
        has_tp_allreduce,
        "TP all-reduce emitted alongside EP collectives"
    );
}
