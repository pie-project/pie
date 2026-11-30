//! Teacher-forced logits `rel_rmse` gate for 1-GPU, 2-process ROCm `TP=2` over
//! `CommTransportKind::HipIpc`.
//!
//! Rank 0 is a local `ShardCore` in this process; rank 1 is a real
//! `server::shard_host` daemon in a child OS process sharing `hip:0`, reached
//! through `Shard::connect`, so `hipIpcOpenMemHandle` runs across two genuine
//! processes. Logits must match the 1-rank oracle within the CUDA `TP=2`
//! tolerances, and both ranks must report zero unrecorded/eager fires and zero
//! host syncs.
#![cfg(all(feature = "rocm", feature = "net", unix))]

mod common;

use std::collections::BTreeMap;
use std::io::Read;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind, HandshakePolicy,
    HostCoordinator, PeerEndpoint,
};
use common::{
    CUDA_ZT, DECODE_STEPS, argmax, assert_recorded_tallies, gpu_load_req, open_cuda, rel_rmse,
    run_teacher_forced,
};
use engine::wire::{
    CommId, MeshDims, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan, StageAssignment,
};
use poem_ir::Platform;
use shard::group::ShardGroup;
use shard::remote::RemoteConnectConfig;
use shard::{Shard, ShardCore};

const TOKEN: &str = "single-gpu-rocm-tp2-hipipc-logits-secret";
const CHILD_ENV: &str = "PIE_ROCM_TP2_CHILD";

/// Kills the shard-host child on every exit path, panics included.
struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Child half: serves one `cuda` (HIP) backend over `shard_host` until the
/// parent closes our stdin, then exits.
#[test]
fn rocm_tp2_shard_host_child() {
    let Some(dir) = std::env::var_os(CHILD_ENV) else {
        return;
    };
    let dir = PathBuf::from(dir);
    let home = dir.join("child-home");
    std::fs::create_dir_all(&home).unwrap();
    let server = server::shard_host::start(server::shard_host::ShardHostConfig {
        listen: SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        auth_token_file: dir.join("token"),
        engine: "cuda".into(),
        device: Some("cuda:0".into()),
        seed: None,
        checkpoint: None,
        abort_grace: Duration::from_secs(5),
        exit_on_fatal_disconnect: false,
        home,
    })
    .expect("start shard host");
    let tmp_addr = dir.join("addr.tmp");
    std::fs::write(&tmp_addr, server.bound_addr().to_string()).unwrap();
    std::fs::rename(&tmp_addr, dir.join("addr")).unwrap();
    let mut sink = Vec::new();
    let _ = std::io::stdin().read_to_end(&mut sink);
    server.shutdown();
}

fn spawn_child(dir: &Path) -> (ChildGuard, String) {
    let exe = std::env::current_exe().expect("current_exe");
    let child = Command::new(exe)
        .args([
            "--exact",
            "rocm_tp2_shard_host_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, dir)
        .stdin(Stdio::piped())
        .spawn()
        .expect("spawn shard-host child");
    let mut guard = ChildGuard(child);
    let addr_file = dir.join("addr");
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        if let Ok(addr) = std::fs::read_to_string(&addr_file) {
            return (guard, addr);
        }
        if let Some(status) = guard.0.try_wait().expect("try_wait") {
            panic!("shard-host child exited before binding: {status}");
        }
        assert!(
            Instant::now() < deadline,
            "shard-host child did not bind within 120 s"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn single_gpu_rocm_tp2_hipipc_teacher_forced_logits_gate() {
    let ckpt = PathBuf::from(CUDA_ZT);
    if !ckpt.exists() {
        eprintln!(
            "skipping single_gpu_rocm_tp2_hipipc_teacher_forced_logits_gate: missing {CUDA_ZT}"
        );
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let shared_cache = tmp.path().join("hip-cache");
    std::fs::create_dir_all(&shared_cache).unwrap();
    std::fs::write(tmp.path().join("token"), TOKEN).unwrap();

    // 1. 1-rank oracle on `hip:0`, in this process.
    let (ref_tokens, ref_logits) = {
        let mut shard = Shard::local(Box::new(ShardCore::new(open_cuda(&shared_cache))));
        let loaded = shard
            .load(gpu_load_req(
                "qwen3-0.6b-bf16-kv-bf16",
                Platform::Cuda,
                &ckpt,
                1,
            ))
            .expect("load 1-rank");
        run_teacher_forced(&mut shard, &loaded, None)
    };

    // 2. Rank 1 in a child process; rank 0 here. Both share `hip:0` and
    // all-reduce over HipIpc, rendezvousing through one UDS coordinator.
    let (_child, child_addr) = spawn_child(tmp.path());
    let policy = HandshakePolicy::open_loopback(CommId::DEFAULT_TP, 2)
        .with_shared_secret("shard-auth", TOKEN.to_string());
    let tp_coord =
        HostCoordinator::bind_uds(tmp.path().join("tp.sock"), policy, None).expect("bind UDS");
    let tp_addr = comm::format_transport_addr(tp_coord.addr());

    let base_req = gpu_load_req("qwen3-0.6b-bf16-kv-bf16-tp2", Platform::Cuda, &ckpt, 1);
    let layer_count =
        poem_ir::GlobalAnalysis::from_trace(&base_req.trace).map_or(0, |ga| ga.decoder_layers);

    let mut shard_plans = BTreeMap::new();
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
                        transport: CommTransportKind::HipIpc,
                        world_size: 2,
                        local_rank: rank,
                        peers: vec![PeerEndpoint {
                            rank: 1 - rank,
                            node_id: "coord".into(),
                            address: tp_addr.clone(),
                            device_ordinal: Some(0),
                        }],
                        auth: CommAuth::SharedSecret {
                            token_id: "shard-auth".into(),
                        },
                    }],
                },
                global_analysis: None,
            },
        );
    }
    let mut shards = BTreeMap::new();
    shards.insert(
        0,
        Shard::local(Box::new(
            ShardCore::new(open_cuda(&shared_cache)).with_auth_token(TOKEN.to_string()),
        )),
    );
    shards.insert(
        1,
        Shard::connect(&child_addr, RemoteConnectConfig::new(TOKEN)).expect("connect rank 1"),
    );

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
    assert_recorded_tallies(
        &group,
        "single_gpu_rocm_tp2_hipipc",
        (DECODE_STEPS + 1) as u64,
    );
    let per = group.per_shard_live().expect("per_shard_live");
    assert_eq!(per.len(), 2, "both TP ranks report tallies");
    for (sid, (_, tallies)) in &per {
        let host_syncs = tallies
            .iter()
            .find(|(n, _)| n == "host_syncs")
            .map_or(0, |(_, v)| *v);
        eprintln!("single_gpu_rocm_tp2_hipipc shard={sid}: host_syncs={host_syncs}");
        assert_eq!(host_syncs, 0, "shard {sid} host syncs");
    }

    let rmses: Vec<f64> = (0..=DECODE_STEPS)
        .map(|s| rel_rmse(&ref_logits[s], &tp_logits[s]))
        .collect();
    let max_rmse = rmses.iter().copied().fold(0.0f64, f64::max);
    let mean_rmse = rmses.iter().sum::<f64>() / rmses.len() as f64;
    let matches = (0..=DECODE_STEPS)
        .filter(|&s| argmax(&ref_logits[s]) == argmax(&tp_logits[s]))
        .count();
    eprintln!(
        "1-GPU ROCm TP=2 (HipIpc, 2 processes) vs T=1 ({} steps): mean={mean_rmse:.6}, max={max_rmse:.6}, argmax={matches}/{}",
        DECODE_STEPS + 1,
        DECODE_STEPS + 1
    );
    assert!(
        max_rmse < 3.5e-2 && mean_rmse < 2.0e-2 && matches >= 30,
        "1-GPU ROCm TP=2 logits exceeded tolerance: mean={mean_rmse:.6}, max={max_rmse:.6}, argmax={matches}/{}",
        DECODE_STEPS + 1
    );
}
