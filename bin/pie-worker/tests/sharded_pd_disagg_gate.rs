//! Sharded P/D disaggregation: a hybrid (full, windowed and recurrent) model's
//! prefill on a TP=2 group, resharded through a live pool into a TP=1 decode
//! shard, continues as the single-rank oracle does.

mod common;

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;

use common::{bind_tcp_coord, comm_channel, rel_rmse, start_tcp_pool};

#[test]
fn sharded_pd_hybrid_recurrent_windowed_continuation_gate() {
    use backend_cpu::{CpuBackend, deterministic_weights};
    use comm::{CommConfig, CommGroupKind, CommTransportKind};
    use engine::fire::{FrameSubmission, KvDelta, Lane, LaneRecord, Readout, Step, TOP_RUNG};
    use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
    use engine::wire::{
        CommId, MeshDims, PageKind, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan,
        ShardMutation, StageAssignment,
    };
    use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops};
    use poem_compiler::project::{MeshPlan, project_all_stages};
    use shard::Shard;
    use shard::group::ShardGroup;

    const VOCAB: u32 = 32;
    const WIDTH: u64 = 32;
    const HEAD_DIM: u32 = 16;
    const HEADS: u32 = 4;
    const CONV_W: u32 = 4;

    struct HybridModel;
    impl ForwardHybrid for HybridModel {
        fn states(&self) -> StateRows {
            let mut spec = StateRows::new();
            let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
            spec.kv("kv_full", Dtype::F32, [plane, plane], HEAD_DIM);
            spec.kv("kv_win", Dtype::F32, [plane, plane], HEAD_DIM)
                .window(32);
            spec.state("conv_state", [u64::from(CONV_W - 1), WIDTH], Dtype::F32);
            spec
        }
        fn forward(&self, inputs: Input) {
            let w = |n: &str, o: u64, i: u64| Weight::sym(n, [o, i], Dtype::F32);
            let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
            let table = w("embed", u64::from(VOCAB), WIDTH);
            let mut x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
            for (tag, row) in [("0", "kv_full"), ("1", "kv_win")] {
                let q = ops::linear::matmul(&x, &w(&format!("q{tag}"), plane, WIDTH));
                let k = ops::linear::matmul(&x, &w(&format!("k{tag}"), plane, WIDTH));
                let v = ops::linear::matmul(&x, &w(&format!("v{tag}"), plane, WIDTH));
                ops::attn::kv_append(
                    &k,
                    Some(&v),
                    inputs.kv(row),
                    &inputs.write_page(row),
                    &inputs.write_offset(row),
                );
                let a = ops::attn::attend(
                    &q, &inputs, row, HEADS, HEADS, HEAD_DIM, 0.25, None, None, None, true, None,
                    None, false, false,
                );
                let h = ops::linear::matmul(&a, &w(&format!("o{tag}"), WIDTH, plane));
                x = ops::elemwise::residual_add(&x, &h);
            }
            let c_out = ops::ssm::short_conv(
                &x,
                &w("conv_w", WIDTH, u64::from(CONV_W)),
                inputs.state("conv_state"),
                CONV_W,
                None,
            );
            let logits = ops::linear::lm_head(&ops::elemwise::residual_add(&x, &c_out), &table);
            poem::output("logits", &logits, None);
        }
    }

    let make_req = |trace| LoadRequest {
        trace,
        checkpoint: Checkpoint::None,
        budgets: Budgets {
            max_lanes: 4,
            max_tokens: 64,
            buckets: vec![1, 16, 32, 64],
            page_size: 16,
            max_context: 128,
            slots: 4,
            ..Budgets::default()
        },
        residency: Residency::default(),
        ordinal: 0,
        frames_in_flight: 1,
        steps: engine::StepRules::default(),
        contract: None,
    };
    let make_step = |tokens: &[u32], start_pos: u32, pages: &[u32], record: u32| Step {
        lanes: vec![Lane {
            slot: 0,
            tokens: tokens.to_vec(),
            positions: (start_pos..start_pos + tokens.len() as u32).collect(),
            kv: KvDelta {
                held: start_pos,
                folded: start_pos,
                write_end: start_pos + tokens.len() as u32,
                readable: start_pos,
                set: 0,
            },
            readout: Readout::Last,
            tables: vec![(engine::chunk::ShapeId(0), pages.to_vec())],
            record: LaneRecord::Pieces(vec![(
                engine::chunk::ShapeId(u32::MAX),
                vec![[record, record]],
            )]),
            ..Lane::default()
        }],
        ..Step::default()
    };

    let trace = poem::trace_hybrid("tiny-hybrid-pd", &HybridModel, Platform::Cuda);
    let weights = deterministic_weights(1337);
    let prompt: Vec<u32> = (0..32).map(|i| (i * 7 + 3) % VOCAB).collect();
    let suffix: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % VOCAB).collect();

    // 1. Solo TP=1 oracle.
    let mut oracle = Shard::local(Box::new(CpuBackend::with_weights(Arc::clone(&weights))));
    oracle.load(make_req(trace.clone())).expect("load oracle");
    oracle
        .apply(vec![ShardMutation::AllocPages {
            kind: PageKind::Kv,
            pages: vec![0, 1, 2],
        }])
        .unwrap();
    let _ = oracle
        .submit(&FrameSubmission::of(
            TOP_RUNG,
            make_step(&prompt, 0, &[0, 1], 1),
        ))
        .unwrap();
    let oracle_logits: Vec<Vec<f32>> = suffix
        .iter()
        .enumerate()
        .map(|(i, &tok)| {
            oracle
                .submit(&FrameSubmission::of(
                    TOP_RUNG,
                    make_step(&[tok], 32 + i as u32, &[0, 1, 2], 1),
                ))
                .unwrap()
                .steps[0]
                .readouts[0]
                .values
                .clone()
        })
        .collect();

    // 2. Live TCP pool + Asymmetric Prefill TP=2 -> ExportKvToPool.
    let (pool_addr, pool_stop_tx) = start_tcp_pool(64 << 20);
    let projected = project_all_stages(&trace, &MeshPlan::new(1, 2, 1)).expect("project tp=2");
    let ps = &projected[0];
    let (tp_coord, tp_addr) = bind_tcp_coord(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        CommId::DEFAULT_TP,
        2,
        None,
    );
    let prefill_shards = (0u32..2)
        .map(|r| {
            (
                r,
                Shard::local(Box::new(CpuBackend::with_weights(Arc::clone(&weights)))),
            )
        })
        .collect();
    let prefill_plans = (0u32..2)
        .map(|r| {
            (
                r,
                ShardLoadPlan {
                    handshake: ShardHandshake::default(),
                    coord: ShardCoord {
                        dp_rank: 0,
                        ep_rank: 0,
                        ep_size: 1,
                        pp_stage: 0,
                        pp_size: 1,
                        tp_rank: r,
                        tp_size: 2,
                    },
                    request: make_req(ps.trace.clone()),
                    comm: CommConfig {
                        channels: vec![comm_channel(
                            CommId::DEFAULT_TP,
                            CommGroupKind::Tp,
                            CommTransportKind::Tcp,
                            2,
                            r,
                            1 - r,
                            &tp_addr,
                            false,
                        )],
                        overlay_root: None,
                    },
                    global_analysis: None,
                },
            )
        })
        .collect();
    let prefill_group_plan = ShardGroupPlan {
        replica_id: 0,
        mesh: MeshDims {
            dp: 1,
            ep: 1,
            pp: 1,
            tp: 2,
        },
        stages: vec![StageAssignment {
            pp_stage: 0,
            tp_size: 2,
            layer_start: ps.stage.layer_start,
            layer_end: ps.stage.layer_end,
            shard_ids: vec![0, 1],
            backend_kind: "cpu".into(),
        }],
        wave_depth: 1,
        comm: Default::default(),
    };
    let mut prefill_group =
        ShardGroup::open(&prefill_group_plan, prefill_plans, prefill_shards).expect("open tp2");
    prefill_group.attach_comm_coordinators(vec![tp_coord]);
    prefill_group.alloc_pages(PageKind::Kv, &[10, 11]).unwrap();
    let _ = prefill_group
        .submit(&FrameSubmission::of(
            TOP_RUNG,
            make_step(&prompt, 0, &[10, 11], 7),
        ))
        .unwrap();

    let logical_keys = [[0xA1u8; 32], [0xB2u8; 32]];
    let pool = pool_addr.to_string();
    let unnamed = (prefill_group.export_kv_to_pool(&pool, &logical_keys, &[10, 11], None))
        .expect_err("the pages alone are not the sequence");
    assert!(unnamed.to_string().contains("record"), "{unnamed}");
    let (exported_bytes, src_layouts) = prefill_group
        .export_kv_to_pool(&pool, &logical_keys, &[10, 11], Some(7))
        .unwrap();
    assert_eq!(src_layouts.len(), 2);
    assert!(exported_bytes > 0);
    assert!(
        src_layouts[0]
            .layers
            .iter()
            .any(|l| matches!(l.kind, state::LayerKind::WindowedKv { window: 32 }))
    );
    assert!(
        src_layouts[0].layers.iter().any(
            |l| matches!(l.kind, state::LayerKind::Recurrent { state_bytes } if state_bytes > 0)
        )
    );

    // 3. Fresh Decode TP=1 -> ImportKvFromPool -> continue decode.
    let mut decode_shard = Shard::local(Box::new(CpuBackend::with_weights(Arc::clone(&weights))));
    decode_shard.load(make_req(trace)).unwrap();
    decode_shard
        .apply(vec![ShardMutation::AllocPages {
            kind: PageKind::Kv,
            pages: vec![20, 21, 22],
        }])
        .unwrap();
    let imported_bytes = decode_shard
        .import_kv_from_pool(&pool, &src_layouts, &logical_keys, &[20, 21], Some(9))
        .unwrap();
    assert!(imported_bytes > 0);

    let max_err = suffix
        .iter()
        .enumerate()
        .map(|(i, &tok)| {
            let got = &decode_shard
                .submit(&FrameSubmission::of(
                    TOP_RUNG,
                    make_step(&[tok], 32 + i as u32, &[20, 21, 22], 9),
                ))
                .unwrap()
                .steps[0]
                .readouts[0]
                .values;
            rel_rmse(&oracle_logits[i], got)
        })
        .fold(0.0f64, f64::max);
    eprintln!(
        "hybrid_pd TP=2->Pool->TP=1: exported={exported_bytes}B imported={imported_bytes}B max_rel_rmse={max_err:.2e}"
    );
    assert!(
        max_err < 1e-4,
        "hybrid P/D diverged: max_rel_rmse={max_err}"
    );
    let _ = pool_stop_tx.send(());
}
