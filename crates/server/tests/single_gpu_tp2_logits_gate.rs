//! Teacher-forced logits `rel_rmse` gate for 1-GPU multi-rank CUDA `TP=2`
//! over `comm` UDS+SHM (`CommTransportKind::Shm`).

#![cfg(all(feature = "cuda", feature = "net", unix))]

mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;

use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind, HandshakePolicy,
    HostCoordinator, PeerEndpoint,
};
use common::{
    CUDA_ZT, DECODE_STEPS, argmax, assert_recorded_tallies, gpu_load_req, open_cuda, rel_rmse,
    run_teacher_forced,
};
use engine::Engine;
use engine::wire::{
    CommId, MeshDims, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan, StageAssignment,
};
use poem_ir::Platform;
use shard::group::ShardGroup;
use shard::{EngineBackendAdapter, Shard};

#[test]
fn single_gpu_cuda_tp2_uds_shm_teacher_forced_logits_gate() {
    let cuda_zt = PathBuf::from(CUDA_ZT);
    if !cuda_zt.exists() {
        eprintln!("skipping single_gpu_cuda_tp2_uds_shm_teacher_forced_logits_gate: missing {CUDA_ZT}");
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let shared_cache = tmp.path().join("cuda-cache");
    std::fs::create_dir_all(&shared_cache).unwrap();

    // 1. 1-rank CUDA oracle on `cuda:0`.
    let (ref_tokens, ref_logits) = {
        let mut shard = Shard::local(Box::new(EngineBackendAdapter::from_box(open_cuda(&shared_cache))));
        let loaded = shard.load(gpu_load_req("qwen3-0.6b-bf16-kv-bf16", Platform::Cuda, &cuda_zt, 1)).expect("load 1-rank cuda");
        run_teacher_forced(&mut shard, &loaded, None)
    };

    // 2. 2-rank CUDA `TP=2` sharing `cuda:0` via UDS+SHM `HostCoordinator`.
    let token = "single-gpu-tp2-uds-shm-logits-secret".to_string();
    let policy = HandshakePolicy::open_loopback(CommId::DEFAULT_TP, 2).with_shared_secret("shard-auth", token.clone());
    let tp_coord = HostCoordinator::bind_uds(tmp.path().join("tp.sock"), policy, None).expect("bind UDS");
    let tp_addr = comm::format_transport_addr(tp_coord.addr());

    let base_req = gpu_load_req("qwen3-0.6b-bf16-kv-bf16-tp2", Platform::Cuda, &cuda_zt, 1);
    let layer_count = poem_ir::GlobalAnalysis::from_trace(&base_req.trace).map_or(0, |ga| ga.decoder_layers);

    let mut shard_plans = BTreeMap::new();
    let mut shards = BTreeMap::new();
    for rank in 0u32..2 {
        shard_plans.insert(
            rank,
            ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord { dp_rank: 0, ep_rank: 0, ep_size: 1, pp_stage: 0, pp_size: 1, tp_rank: rank, tp_size: 2 },
                request: base_req.clone(),
                comm: CommConfig {
                    channels: vec![CommChannelConfig {
                        id: CommId::DEFAULT_TP,
                        kind: CommGroupKind::Tp,
                        transport: CommTransportKind::Shm,
                        world_size: 2,
                        local_rank: rank,
                        peers: vec![PeerEndpoint { rank: 1 - rank, node_id: "coord".into(), address: tp_addr.clone(), device_ordinal: None }],
                        auth: CommAuth::SharedSecret { token_id: "shard-auth".into() },
                    }],
                },
                global_analysis: None,
            },
        );
        shards.insert(
            rank,
            Shard::local(Box::new(EngineBackendAdapter::from_box(open_cuda(&shared_cache)).with_auth_token(token.clone()))),
        );
    }

    let plan = ShardGroupPlan {
        replica_id: 0,
        mesh: MeshDims { dp: 1, ep: 1, pp: 1, tp: 2 },
        stages: vec![StageAssignment { pp_stage: 0, tp_size: 2, layer_start: 0, layer_end: layer_count, shard_ids: vec![0, 1], backend_kind: "cuda".into() }],
        wave_depth: 1,
        comm: CommConfig::default(),
    };
    let mut group = ShardGroup::open(&plan, shard_plans, shards).expect("open TP=2 ShardGroup");
    group.attach_comm_coordinators(vec![tp_coord]);
    let loaded = group.loaded().expect("TP=2 loaded");
    let (_, tp_logits) = run_teacher_forced(&mut group, &loaded, Some(&ref_tokens));
    assert_recorded_tallies(&group, "single_gpu_tp2_logits", (DECODE_STEPS + 1) as u64);

    let rmses: Vec<f64> = (0..=DECODE_STEPS).map(|s| rel_rmse(&ref_logits[s], &tp_logits[s])).collect();
    let max_rmse = rmses.iter().copied().fold(0.0f64, f64::max);
    let mean_rmse = rmses.iter().sum::<f64>() / rmses.len() as f64;
    let matches = (0..=DECODE_STEPS).filter(|&s| argmax(&ref_logits[s]) == argmax(&tp_logits[s])).count();
    eprintln!(
        "1-GPU CUDA TP=2 (UDS+SHM) vs T=1 ({} steps): mean={mean_rmse:.6}, max={max_rmse:.6}, argmax={matches}/{}",
        DECODE_STEPS + 1,
        DECODE_STEPS + 1
    );
    assert!(
        max_rmse < 3.5e-2 && mean_rmse < 2.0e-2 && matches >= 30,
        "1-GPU CUDA TP=2 logits exceeded tolerance: mean={mean_rmse:.6}, max={max_rmse:.6}, argmax={matches}/{}",
        DECODE_STEPS + 1
    );
}
