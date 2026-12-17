//! Teacher-forced logits `rel_rmse` gate for 1-GPU, 2-process ROCm `TP=2` over
//! `CommTransportKind::HipIpc`.
//!
//! Rank 0 is a local `ShardCore` in this process; rank 1 is a real
//! `server::rendezvous::join_cluster` follower in a child OS process sharing `hip:0`,
//! reached through `RendezvousListener`, so `hipIpcOpenMemHandle` runs across two genuine
//! processes. Logits must match the 1-rank oracle within the CUDA `TP=2`
//! tolerances, and both ranks must report zero unrecorded/eager fires and zero
//! host syncs.
//!
//! The same child serves stage 1 of a `PP=2` split (stage 0 here) over a live
//! TCP stage edge, held to the same calibrated bounds.
#![cfg(all(feature = "rocm", feature = "net", unix))]

mod common;

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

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
use poem_compiler::project::{MeshPlan, project_all_stages};
use poem_ir::Platform;
use server::rendezvous::{FollowerBackendConfig, RendezvousListener, join_cluster};
use server::tp_gate::{assert_tp_logits_within_bounds, rel_rmse_stats};
use shard::group::ShardGroup;
use shard::{Shard, ShardCore};

const TOKEN: &str = "single-gpu-rocm-tp2-hipipc-logits-secret";
const CHILD_ENV: &str = "PIE_ROCM_TP2_CHILD";
const ROCM_BENIGN_NUDGE: &str = "[kernel]\ndense.batch_until = 64\ndense.batch_weight_mi = 0\ndense.batch_weight_max_mi = 65536\n";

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

/// Kills the shard-host child on every exit path, panics included.
struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Child half: dials the parent's `RendezvousListener` via `join_cluster` and
/// serves one `cuda` (HIP) backend until clean coordinator shutdown.
#[test]
fn rocm_tp2_shard_follower_child() {
    let Some(dir) = std::env::var_os(CHILD_ENV) else {
        return;
    };
    let _ = rustls::crypto::ring::default_provider().install_default();
    let dir = PathBuf::from(dir);
    let cache_dir = dir.join("child-cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let leader_addr = std::fs::read_to_string(dir.join("leader_addr")).expect("read leader_addr");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    rt.block_on(join_cluster(
        leader_addr.trim(),
        FollowerBackendConfig {
            engine: "cuda".into(),
            device: Some("cuda:0".into()),
            auth_token: Some(TOKEN.into()),
            cache_dir,
            abort_grace: Duration::from_secs(5),
            exit_on_fatal_disconnect: false,
            ..FollowerBackendConfig::default()
        },
        None,
        Duration::from_secs(120),
    ))
    .expect("join_cluster as ROCm shard follower");
}

fn spawn_child(dir: &Path) -> (ChildGuard, Shard) {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let mut listener = RendezvousListener::bind(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        Some(TOKEN.to_string()),
    )
    .expect("bind rendezvous listener");
    std::fs::write(dir.join("leader_addr"), listener.local_addr().to_string()).unwrap();

    let exe = std::env::current_exe().expect("current_exe");
    let child = Command::new(exe)
        .args([
            "--exact",
            "rocm_tp2_shard_follower_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, dir)
        .stdin(Stdio::null())
        .spawn()
        .expect("spawn shard follower child");
    let guard = ChildGuard(child);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build test tokio runtime");
    let mut joined = rt
        .block_on(listener.collect_shards(1, Duration::from_secs(120)))
        .expect("collect 1 ROCm shard follower");
    assert_eq!(joined.len(), 1);
    (guard, joined.remove(0).shard)
}

/// Opens a `TP=2` group sharing `hip:0`: rank 0 local, rank 1 the joined
/// follower child. Both all-reduce over HipIpc, rendezvousing through one UDS coordinator.
fn open_tp2_group(dir: &Path, ckpt: &Path, shared_cache: &Path) -> (ChildGuard, ShardGroup) {
    let (child, child_shard) = spawn_child(dir);
    let policy = HandshakePolicy::open_loopback(CommId::DEFAULT_TP, 2)
        .with_shared_secret("shard-auth", TOKEN.to_string());
    let tp_coord = HostCoordinator::bind_uds(dir.join("tp.sock"), policy, None).expect("bind UDS");
    let tp_addr = comm::format_transport_addr(tp_coord.addr());

    let base_req = gpu_load_req("qwen3(size=0p6b)-bf16-kv-bf16-tp2", Platform::Cuda, ckpt, 1);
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
    }
    let mut shards = BTreeMap::new();
    shards.insert(
        0,
        Shard::local(Box::new(
            ShardCore::new(open_cuda(shared_cache)).with_auth_token(TOKEN.to_string()),
        )),
    );
    shards.insert(1, child_shard);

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
    (child, group)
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
    let run_one_rank = |override_toml: Option<&str>, teacher: Option<&[u32]>| {
        let mut shard = Shard::local(Box::new(ShardCore::new(open_cuda_profile(
            &shared_cache,
            override_toml,
        ))));
        let loaded = shard
            .load(gpu_load_req(
                "qwen3(size=0p6b)-bf16-kv-bf16",
                Platform::Cuda,
                &ckpt,
                1,
            ))
            .expect("load 1-rank");
        run_teacher_forced(&mut shard, &loaded, teacher)
    };
    let (ref_tokens, ref_logits) = run_one_rank(None, None);

    // 1b. Benign same-device `T=1` baseline (batch-engine vs hipBLASLt contraction order).
    let (_, nudged_logits) = run_one_rank(Some(ROCM_BENIGN_NUDGE), Some(&ref_tokens));
    let baseline = rel_rmse_stats(&ref_logits, &nudged_logits);

    // 2. Rank 1 in a child process; rank 0 here.
    let (_child, mut group) = open_tp2_group(tmp.path(), &ckpt, &shared_cache);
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

    assert_tp_logits_within_bounds(
        "1-GPU ROCm TP=2 (HipIpc, 2 processes)",
        &ref_logits,
        &tp_logits,
        30,
        Some(baseline),
    );
}

/// Device-wide VRAM in use on card 0, from `rocm-smi`.
fn vram_used() -> u64 {
    let out = Command::new("rocm-smi")
        .args(["--showmeminfo", "vram", "--json"])
        .output()
        .expect("run rocm-smi");
    let text = String::from_utf8_lossy(&out.stdout);
    let key = "\"VRAM Total Used Memory (B)\": \"";
    let at = text.find(key).expect("rocm-smi VRAM used field") + key.len();
    text[at..]
        .split('"')
        .next()
        .and_then(|v| v.parse().ok())
        .expect("parse VRAM used")
}

/// SIGKILLs TP rank 1 while a decode step is in flight. Rank 0's settle must
/// come back as an error (no hang on the HipIpc flag waits), and the VRAM both
/// ranks held must be released: the child's by its death, rank 0's by the
/// group's drop.
#[test]
fn single_gpu_rocm_tp2_hipipc_killed_rank_faults_without_hang() {
    use engine::chunk::SlotRole;
    use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};

    const SLACK: u64 = 512 << 20;
    let ckpt = PathBuf::from(CUDA_ZT);
    if !ckpt.exists() {
        eprintln!(
            "skipping single_gpu_rocm_tp2_hipipc_killed_rank_faults_without_hang: missing {CUDA_ZT}"
        );
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let shared_cache = tmp.path().join("hip-cache");
    std::fs::create_dir_all(&shared_cache).unwrap();
    std::fs::write(tmp.path().join("token"), TOKEN).unwrap();

    // The baseline counts this process's HIP runtime (context, queues and
    // their save areas), which lives as long as the process does: a clean
    // 1-rank load and drop first, so only what the faulted group held counts.
    {
        let mut solo = Shard::local(Box::new(ShardCore::new(open_cuda(&shared_cache))));
        let loaded = solo
            .load(gpu_load_req(
                "qwen3(size=0p6b)-bf16-kv-bf16",
                Platform::Cuda,
                &ckpt,
                1,
            ))
            .expect("load 1-rank");
        run_teacher_forced(&mut solo, &loaded, None);
    }
    let before = vram_used();
    let (mut child, mut group) = open_tp2_group(tmp.path(), &ckpt, &shared_cache);
    let loaded = group.loaded().expect("TP=2 loaded");
    // A full teacher-forced pass first: every collective is warm and recorded.
    let (tokens, _) = run_teacher_forced(&mut group, &loaded, None);
    let held = vram_used();
    eprintln!("vram before={before} held={held}");

    let decode_word = loaded
        .caps
        .facts
        .table
        .iter()
        .position(|f| *f == poem_ir::Fact::Builtin(poem_ir::Builtin::SingleToken))
        .map_or(0, |bit| 1u64 << bit);
    let kv_shape = loaded
        .caps
        .chunks
        .shapes
        .iter()
        .find(|s| s.role == SlotRole::State)
        .expect("state shape")
        .id;
    // A prefill continuing slot 0 past the teacher-forced pass, at the
    // deployment's largest prefill rung. Rank 1 receives its half over TLS, so
    // a SIGKILL sent right after submit lands before or while rank 1 runs it,
    // with rank 0's stream queued on the collectives' IPC flags. Then a decode
    // step after the peer's death.
    const LONG: u32 = 128;
    let start = (common::PROMPT_TOKENS.len() + DECODE_STEPS) as u32;
    let pages_total = (start + LONG + 1).div_ceil(common::PAGE_SIZE);
    let have = start.div_ceil(common::PAGE_SIZE);
    group
        .alloc_pages(
            engine::wire::PageKind::Kv,
            &(have..pages_total).collect::<Vec<_>>(),
        )
        .expect("alloc pages for the long prefill");
    let last = *tokens.last().unwrap();
    let step_at = |pos: u32, n: u32, word: u64| {
        let used = (pos + n).div_ceil(common::PAGE_SIZE);
        let mut step = Step {
            lanes: vec![Lane {
                slot: 0,
                word,
                tokens: (0..n)
                    .map(|i| {
                        if i == 0 {
                            last
                        } else {
                            (last + i) % 1000 + 100
                        }
                    })
                    .collect(),
                positions: (pos..pos + n).collect(),
                kv: KvDelta {
                    held: pos,
                    folded: pos,
                    write_end: pos + n,
                    readable: pos,
                    set: 0,
                },
                readout: Readout::Last,
                tables: vec![(kv_shape, (0..used).collect())],
                ..Lane::default()
            }],
            ..Step::default()
        };
        let comp = engine::StepComposition::of(&step.lanes);
        step.shape = Some(loaded.caps.steps.shapes.fire_shape(&comp).expect("rung"));
        step
    };
    let (in_flight, after_death) = (
        step_at(start, LONG, 0),
        step_at(start + LONG, 1, decode_word),
    );

    // The worker owns the group: it submits a step, SIGKILLs rank 1 while that
    // step is in flight and reaps it, then settles. If that step still
    // completes, the next step, whose collectives would wait on a dead peer's
    // IPC flags, must fail. Neither may hang.
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let run = |group: &mut ShardGroup, step: Step| -> Result<(), String> {
            let mut ticket = group
                .submit(&FrameSubmission { steps: vec![step] })
                .map_err(|e| e.to_string())?;
            group.settle_frame(&mut ticket).map_err(|e| e.to_string())
        };
        let first = match group.submit(&FrameSubmission {
            steps: vec![in_flight],
        }) {
            Ok(mut ticket) => {
                child.0.kill().expect("SIGKILL rank 1");
                let status = child.0.wait().expect("reap rank 1");
                eprintln!(
                    "rank 1 exit status: {status}; vram after its death={}",
                    vram_used()
                );
                group.settle_frame(&mut ticket).map_err(|e| e.to_string())
            }
            Err(e) => Err(e.to_string()),
        };
        let second = if first.is_ok() {
            Some(run(&mut group, after_death))
        } else {
            None
        };
        let faults = group.drain_faults();
        let _ = tx.send((first, second, faults.len()));
        drop(group);
        drop(child);
    });
    let (first, second, faults) = rx
        .recv_timeout(Duration::from_secs(120))
        .unwrap_or_else(|e| panic!("steps after killing TP rank 1: {e:?} (Timeout = hung 120 s)"));
    eprintln!("killed-rank in_flight={first:?} after_death={second:?} faults_recorded={faults}");
    assert!(
        first.is_err() || matches!(second, Some(Err(_))),
        "a TP step must fault once its peer is dead: in_flight={first:?} after_death={second:?}"
    );

    let worker_done = Instant::now() + Duration::from_secs(120);
    while !worker.is_finished() {
        assert!(
            Instant::now() < worker_done,
            "group drop after the fault hung for 120 s"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    worker.join().expect("worker thread");
    let after = vram_used();
    eprintln!("vram before={before} held={held} after={after}");
    assert!(
        after <= before + SLACK,
        "VRAM not reclaimed: before={before} after={after} (slack {SLACK})"
    );
}

/// Opens a `PP=2` group sharing `hip:0`: stage 0 local, stage 1 the shard-host
/// child, the stage edge over a live TCP coordinator.
fn open_pp2_group(dir: &Path, ckpt: &Path, shared_cache: &Path) -> (ChildGuard, ShardGroup) {
    let (child, child_shard) = spawn_child(dir);
    let edge = CommId(100);
    let edge_coord = HostCoordinator::bind_tcp(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        HandshakePolicy::open_loopback(edge, 2).with_shared_secret("shard-auth", TOKEN.to_string()),
        None,
    )
    .expect("bind TCP edge coordinator");
    let edge_addr = comm::format_transport_addr(edge_coord.addr());

    let base_req = gpu_load_req("qwen3(size=0p6b)-bf16-kv-bf16", Platform::Cuda, ckpt, 2);
    let stages =
        project_all_stages(&base_req.trace, &MeshPlan::new(2, 1, 1)).expect("project PP=2");
    let stage = |s: u32| {
        stages
            .iter()
            .find(|p| p.stage.pp_stage == s)
            .expect("stage")
    };

    let mut shard_plans = BTreeMap::new();
    let mut assignments = Vec::new();
    for s in 0u32..2 {
        let mut request = base_req.clone();
        request.trace = stage(s).trace.clone();
        shard_plans.insert(
            s,
            ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord {
                    dp_rank: 0,
                    ep_rank: 0,
                    ep_size: 1,
                    pp_stage: s,
                    pp_size: 2,
                    tp_rank: 0,
                    tp_size: 1,
                },
                request,
                comm: CommConfig {
                    channels: vec![CommChannelConfig {
                        id: edge,
                        kind: CommGroupKind::PpEdge {
                            src_stage: 0,
                            dst_stage: 1,
                        },
                        transport: CommTransportKind::Tcp,
                        world_size: 2,
                        local_rank: s,
                        peers: vec![PeerEndpoint {
                            rank: 1 - s,
                            node_id: "coord".into(),
                            address: edge_addr.clone(),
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
        assignments.push(StageAssignment {
            pp_stage: s,
            tp_size: 1,
            layer_start: stage(s).stage.layer_start,
            layer_end: stage(s).stage.layer_end,
            shard_ids: vec![s],
            backend_kind: "cuda".into(),
        });
    }
    let mut shards = BTreeMap::new();
    shards.insert(
        0,
        Shard::local(Box::new(
            ShardCore::new(open_cuda(shared_cache)).with_auth_token(TOKEN.to_string()),
        )),
    );
    shards.insert(1, child_shard);
    let plan = ShardGroupPlan {
        replica_id: 0,
        mesh: MeshDims {
            dp: 1,
            ep: 1,
            pp: 2,
            tp: 1,
        },
        stages: assignments,
        wave_depth: 2,
        comm: CommConfig::default(),
    };
    let mut group = ShardGroup::open(&plan, shard_plans, shards).expect("open PP=2 ShardGroup");
    group.attach_comm_coordinators(vec![edge_coord]);
    (child, group)
}

#[test]
fn single_gpu_rocm_pp2_tcp_teacher_forced_logits_gate() {
    let ckpt = PathBuf::from(CUDA_ZT);
    if !ckpt.exists() {
        eprintln!("skipping single_gpu_rocm_pp2_tcp_teacher_forced_logits_gate: missing {CUDA_ZT}");
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let shared_cache = tmp.path().join("hip-cache");
    std::fs::create_dir_all(&shared_cache).unwrap();
    std::fs::write(tmp.path().join("token"), TOKEN).unwrap();

    let run_one_stage = |override_toml: Option<&str>, teacher: Option<&[u32]>| {
        let mut shard = Shard::local(Box::new(ShardCore::new(open_cuda_profile(
            &shared_cache,
            override_toml,
        ))));
        let loaded = shard
            .load(gpu_load_req(
                "qwen3(size=0p6b)-bf16-kv-bf16",
                Platform::Cuda,
                &ckpt,
                2,
            ))
            .expect("load 1-stage");
        run_teacher_forced(&mut shard, &loaded, teacher)
    };
    let (ref_tokens, ref_logits) = run_one_stage(None, None);
    let (_, nudged_logits) = run_one_stage(Some(ROCM_BENIGN_NUDGE), Some(&ref_tokens));
    let baseline = rel_rmse_stats(&ref_logits, &nudged_logits);

    let (_child, mut group) = open_pp2_group(tmp.path(), &ckpt, &shared_cache);
    let loaded = group.loaded().expect("PP=2 loaded");
    let (_, pp_logits) = run_teacher_forced(&mut group, &loaded, Some(&ref_tokens));
    assert_recorded_tallies(&group, "single_gpu_rocm_pp2_tcp", (DECODE_STEPS + 1) as u64);

    assert_tp_logits_within_bounds(
        "1-GPU ROCm PP=2 (TCP edge, 2 processes)",
        &ref_logits,
        &pp_logits,
        30,
        Some(baseline),
    );
}
