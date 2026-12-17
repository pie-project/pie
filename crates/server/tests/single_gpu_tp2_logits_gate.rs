//! Teacher-forced logits `rel_rmse` gate for 1-GPU multi-rank CUDA `TP=2`
//! over `comm` UDS+SHM (`CommTransportKind::Shm`), covering both the device's
//! resolved profile and an explicit `kernel.elemwise.rows_vec = false` profile
//! (the default on unprofiled architectures such as sm_121 / sm_87 / sm_110).

#![cfg(all(feature = "cuda", feature = "net", unix))]

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind, HandshakePolicy,
    HostCoordinator, PeerEndpoint,
};
use common::{
    CUDA_ZT, DECODE_STEPS, assert_recorded_tallies, gpu_load_req, open_cuda, run_teacher_forced,
};
use engine::wire::{
    CommId, MeshDims, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan, StageAssignment,
};
use poem_ir::Platform;
use server::tp_gate::{assert_tp_logits_within_bounds, rel_rmse_stats};
use shard::group::ShardGroup;
use shard::{Shard, ShardCore};

const ROWS_VEC_TRUE: &str = "[kernel]\nelemwise.rows_vec = true\n";
const ROWS_VEC_FALSE: &str = "[kernel]\nelemwise.rows_vec = false\n";

fn open_cuda_profile(
    cache_dir: &Path,
    toml_override: Option<&str>,
) -> Box<dyn engine::driver::DeviceDriver> {
    match toml_override {
        None => open_cuda(cache_dir),
        Some(overrides) => {
            let boot = backend_cuda::DeviceBoot {
                ordinal: 0,
                world: backend_cuda::World::default(),
                comm: None,
                knobs: backend_cuda::Knobs {
                    measuring: engine::rates::Measuring::Skip,
                    chip: Some(backend_cuda::chip::profile(overrides)),
                    ..Default::default()
                },
                cache_dir: Some(cache_dir.to_path_buf()),
            };
            Box::new(
                backend_cuda::open(boot, runtime::engine::load::contract_for)
                    .expect("open backend_cuda with profile override"),
            )
        }
    }
}

fn run_tp2_logits_gate(label: &str, toml_override: Option<&str>) {
    let cuda_zt = PathBuf::from(CUDA_ZT);
    if !cuda_zt.exists() {
        eprintln!("skipping {label}: missing {CUDA_ZT}");
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let shared_cache = tmp.path().join("cuda-cache");
    std::fs::create_dir_all(&shared_cache).unwrap();

    // 1. 1-rank CUDA oracle on `cuda:0`.
    let run_one_rank = |override_toml: Option<&str>, teacher: Option<&[u32]>| {
        let mut shard = Shard::local(Box::new(ShardCore::new(open_cuda_profile(
            &shared_cache,
            override_toml,
        ))));
        let loaded = shard
            .load(gpu_load_req(
                "qwen3(size=0p6b)-bf16-kv-bf16",
                Platform::Cuda,
                &cuda_zt,
                1,
            ))
            .expect("load 1-rank cuda");
        run_teacher_forced(&mut shard, &loaded, teacher)
    };
    let (ref_tokens, ref_logits) = run_one_rank(toml_override, None);

    // 1b. Benign same-device `T=1` baseline (flipping `kernel.elemwise.rows_vec`).
    let baseline = {
        let primary_alt = if toml_override == Some(ROWS_VEC_FALSE) {
            ROWS_VEC_TRUE
        } else {
            ROWS_VEC_FALSE
        };
        let (_, alt_logits) = run_one_rank(Some(primary_alt), Some(&ref_tokens));
        let stats = rel_rmse_stats(&ref_logits, &alt_logits);
        if stats.max == 0.0 && toml_override.is_none() {
            // Default profile already ran with `rows_vec = false`; compare against `true`.
            let (_, alt_true) = run_one_rank(Some(ROWS_VEC_TRUE), Some(&ref_tokens));
            rel_rmse_stats(&ref_logits, &alt_true)
        } else {
            stats
        }
    };

    // 2. 2-rank CUDA `TP=2` sharing `cuda:0` via UDS+SHM `HostCoordinator`.
    let token = format!("single-gpu-tp2-uds-shm-logits-secret-{label}");
    let policy = HandshakePolicy::open_loopback(CommId::DEFAULT_TP, 2)
        .with_shared_secret("shard-auth", token.clone());
    let tp_coord =
        HostCoordinator::bind_uds(tmp.path().join("tp.sock"), policy, None).expect("bind UDS");
    let tp_addr = comm::format_transport_addr(tp_coord.addr());

    let base_req = gpu_load_req(
        "qwen3(size=0p6b)-bf16-kv-bf16-tp2",
        Platform::Cuda,
        &cuda_zt,
        1,
    );
    let layer_count =
        poem_ir::GlobalAnalysis::from_trace(&base_req.trace).map_or(0, |ga| ga.decoder_layers);

    let mut shard_plans = BTreeMap::new();
    let mut shards = BTreeMap::new();
    for rank in 0u32..2 {
        shard_plans.insert(
            rank,
            ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord {
                    dp_rank: 0,
                    ep_rank: 0,
                    ep_size: 1,
                    pp_stage: 0,
                    pp_size: 1,
                    tp_rank: rank,
                    tp_size: 2,
                },
                request: base_req.clone(),
                comm: CommConfig {
                    channels: vec![CommChannelConfig {
                        id: CommId::DEFAULT_TP,
                        kind: CommGroupKind::Tp,
                        transport: CommTransportKind::Shm,
                        world_size: 2,
                        local_rank: rank,
                        peers: vec![PeerEndpoint {
                            rank: 1 - rank,
                            node_id: "coord".into(),
                            address: tp_addr.clone(),
                            device_ordinal: None,
                            trunks: Vec::new(),
                        }],
                        auth: CommAuth::SharedSecret {
                            token_id: "shard-auth".into(),
                        },
                        topology: comm::CommTopology::Star,
                        listen_addr: None,
                    }],
                    overlay_root: None,
                },
                global_analysis: None,
            },
        );
        shards.insert(
            rank,
            Shard::local(Box::new(
                ShardCore::new(open_cuda_profile(&shared_cache, toml_override))
                    .with_auth_token(token.clone()),
            )),
        );
    }

    let plan = ShardGroupPlan {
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
            layer_start: 0,
            layer_end: layer_count,
            shard_ids: vec![0, 1],
            backend_kind: "cuda".into(),
        }],
        wave_depth: 1,
        comm: CommConfig::default(),
    };
    let mut group = ShardGroup::open(&plan, shard_plans, shards).expect("open TP=2 ShardGroup");
    group.attach_comm_coordinators(vec![tp_coord]);
    let loaded = group.loaded().expect("TP=2 loaded");
    let (_, tp_logits) = run_teacher_forced(&mut group, &loaded, Some(&ref_tokens));
    assert_recorded_tallies(&group, label, (DECODE_STEPS + 1) as u64);
    assert_tp_logits_within_bounds(label, &ref_logits, &tp_logits, 30, Some(baseline));
}

#[test]
fn single_gpu_cuda_tp2_uds_shm_teacher_forced_logits_gate() {
    run_tp2_logits_gate("single_gpu_tp2_logits", None);
}

#[test]
fn single_gpu_cuda_tp2_uds_shm_rows_vec_false_teacher_forced_logits_gate() {
    run_tp2_logits_gate("single_gpu_tp2_logits_rows_vec_false", Some(ROWS_VEC_FALSE));
}
