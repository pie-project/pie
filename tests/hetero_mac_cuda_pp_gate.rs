//! Gate (M4): Mac (Metal) <-> Linux (CUDA) Cross-Host Heterogeneous PP=2 Gate.
//!
//! Exercises true cross-accelerator, cross-host heterogeneous pipeline parallelism:
//! - Stage 0 (layers 0..14): Linux CUDA (`cuda:0`, `Qwen3-0.6B` `.cuda.zt`)
//! - Stage 1 (layers 14..28): Mac Metal (`pie shard --engine metal`, `Qwen3-0.6B` `.metal.zt`)
//!   reached over authenticated TLS 1.3 via `PIE_MAC_SHARD_ADDR` (e.g. a local SOCKS5 forwarder
//!   `127.0.0.1:19100 -> localhost:1055 -> <mac-host>:9100`), with `HostBridge` TCP edge
//!   `PIE_PP_COMM_BIND` / `PIE_PP_COMM_ADVERTISE` tunnelled via `ssh -R`.
//!
//! Verifies both:
//! 1. **Teacher-forced full-vocab `[151936]` `f32` logits `rel_rmse` gate** comparing:
//!    - Solo CUDA (`P=1`),
//!    - Solo remote Metal (`P=1`),
//!    - Heterogeneous CUDA (Stage 0) + Metal (Stage 1) (`PP=2`),
//!      asserting BOTH `hetero_vs_cuda` and `hetero_vs_metal` `rel_rmse` within BF16 cross-backend
//!      tolerance AND `unrecorded=0, eager=0, compiled=0, built_in_fire=0` on BOTH stages.
//! 2. **Real `pie serve --engine cuda --pp-shards local,<mac>`** end-to-end HTTP
//!    `/v1/chat/completions` serving across CUDA Stage 0 + Metal Stage 1, asserting valid
//!    generation and `unrecorded=0, eager=0, compiled=0, built_in_fire=0` in
//!    `shard serving live tallies` for BOTH `shard_id=0 (backend=cuda)` and
//!    `shard_id=1 (backend=metal)`.
//!
//! Skips cleanly unless `PIE_MAC_SHARD_ADDR` and `PIE_MAC_AUTH_TOKEN_FILE` are set.

#![cfg(feature = "cuda")]

mod common;

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind, HandshakePolicy,
    HostCoordinator, PeerEndpoint, TransportAddr,
};
use common::{
    ProcessGuard, argmax, assert_live_tallies, free_loopback_addr, pie_bin, post_chat_completion,
    rel_rmse, resolve_cuda_zt, spawn_shard,
};
use engine::Engine;
use engine::chunk::{ShapeId, SlotRole};
use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
use engine::load::{Allowance, Budgets, LoadRequest, Residency};
use engine::wire::{
    CommId, MeshDims, PageKind, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan,
    StageAssignment,
};
use poem_compiler::project::{MeshPlan, project_all_stages};
use shard::Shard;
use shard::group::ShardGroup;
use shard::remote::RemoteConnectConfig;

const PAGE_SIZE: u32 = 16;
const DECODE_STEPS: usize = 8;
const PROMPT_TOKENS: [u32; 16] = [
    151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198, 785,
];

fn budgets() -> Budgets {
    Budgets {
        max_lanes: 16,
        max_tokens: 256,
        buckets: Vec::new(),
        max_adapters: 0,
        page_size: PAGE_SIZE,
        max_context: 512,
        context_declared: false,
        slots: 0,
        max_patches: None,
        max_images: None,
        max_voxels: None,
        max_clips: None,
    }
}

fn cuda_residency() -> Residency {
    Residency {
        device: Allowance {
            budget: Some(8u64 << 30),
        },
        device_kv_budget: Some(256u64 << 20),
        disk_kv_budget: Some(0),
        ..Default::default()
    }
}

fn metal_residency() -> Residency {
    Residency {
        device: Allowance {
            budget: Some(8u64 << 30),
        },
        device_kv_budget: Some(256u64 << 20),
        host_kv_budget: None,
        disk_kv_budget: Some(0),
        ..Default::default()
    }
}

fn build_load_req(ckpt: &Path, platform: poem::Platform, res: Residency) -> LoadRequest {
    let overrides = runtime::engine::load::Overrides::default();
    runtime::engine::load::request(&overrides, ckpt, platform, budgets(), res, 0, 1)
        .expect("build LoadRequest")
}

fn single_token_word(loaded: &engine::load::Loaded) -> u64 {
    loaded
        .caps
        .facts
        .table
        .iter()
        .position(|f| format!("{f:?}") == "Builtin(SingleToken)")
        .map_or(0, |bit| 1u64 << bit)
}

fn kv_shape_id(loaded: &engine::load::Loaded) -> ShapeId {
    loaded
        .caps
        .chunks
        .shapes
        .iter()
        .find(|s| s.role == SlotRole::State)
        .expect("state shape")
        .id
}

fn make_step(
    kv_shape: ShapeId,
    tokens: &[u32],
    pos_start: u32,
    pages: &[u32],
    word: u64,
    stated: &engine::StatedSteps,
) -> Step {
    let n = tokens.len() as u32;
    let positions: Vec<u32> = (pos_start..pos_start + n).collect();
    let lane = Lane {
        slot: 0,
        tokens: tokens.to_vec(),
        positions,
        kv: KvDelta {
            held: pos_start,
            folded: pos_start,
            write_end: pos_start + n,
            readable: pos_start,
            set: 0,
        },
        readout: Readout::Last,
        tables: vec![(kv_shape, pages.to_vec())],
        word,
        ..Lane::default()
    };
    let mut step = Step {
        lanes: vec![lane],
        ..Step::default()
    };
    let comp = engine::StepComposition::of(&step.lanes);
    let shape = stated
        .shapes
        .fire_shape(&comp)
        .unwrap_or_else(|e| panic!("no recorded rung for {comp}: {e}"));
    assert!(!stated.eager.contains(&shape.id));
    step.shape = Some(shape);
    step
}

fn run_teacher_forced(
    engine: &mut dyn Engine,
    loaded: &engine::load::Loaded,
    teacher_tokens: Option<&[u32]>,
) -> (Vec<u32>, Vec<Vec<f32>>) {
    let stated = loaded.caps.steps.clone();
    let decode_word = single_token_word(loaded);
    let kv_shape = kv_shape_id(loaded);
    let total_tokens = PROMPT_TOKENS.len() + DECODE_STEPS;
    let num_pages = (total_tokens as u32).div_ceil(PAGE_SIZE);
    let pages: Vec<u32> = (0..num_pages).collect();
    engine
        .vm_memory()
        .unwrap()
        .alloc_pages(PageKind::Kv, &pages)
        .unwrap();

    let mut generated = Vec::with_capacity(DECODE_STEPS);
    let mut out = Vec::with_capacity(DECODE_STEPS + 1);
    let prefill_pages = (PROMPT_TOKENS.len() as u32).div_ceil(PAGE_SIZE) as usize;
    let mut ticket = engine
        .submit(&FrameSubmission {
            steps: vec![make_step(
                kv_shape,
                &PROMPT_TOKENS,
                0,
                &pages[..prefill_pages],
                0,
                &stated,
            )],
        })
        .expect("prefill submit");
    engine.settle_frame(&mut ticket).expect("prefill settle");
    let l = ticket.steps[0].readouts[0].values.clone();
    let first = argmax(&l);
    generated.push(first);
    out.push(l);

    for step_idx in 0..DECODE_STEPS {
        let tok = match teacher_tokens {
            Some(ts) => ts[step_idx],
            None => *generated.last().unwrap(),
        };
        let pos = (PROMPT_TOKENS.len() + step_idx) as u32;
        let used = (pos + 1).div_ceil(PAGE_SIZE) as usize;
        let mut ticket = engine
            .submit(&FrameSubmission {
                steps: vec![make_step(
                    kv_shape,
                    &[tok],
                    pos,
                    &pages[..used],
                    decode_word,
                    &stated,
                )],
            })
            .expect("decode submit");
        engine.settle_frame(&mut ticket).expect("decode settle");
        let l = ticket.steps[0].readouts[0].values.clone();
        if step_idx + 1 < DECODE_STEPS {
            generated.push(argmax(&l));
        }
        out.push(l);
    }
    (generated, out)
}

#[test]
fn hetero_mac_metal_cuda_pp2_logits_and_serve_gate() {
    let Ok(mac_addr) = std::env::var("PIE_MAC_SHARD_ADDR") else {
        eprintln!(
            "skipping hetero_mac_metal_cuda_pp2_logits_and_serve_gate: PIE_MAC_SHARD_ADDR unset"
        );
        return;
    };
    let Ok(token_file_str) = std::env::var("PIE_MAC_AUTH_TOKEN_FILE") else {
        eprintln!(
            "skipping hetero_mac_metal_cuda_pp2_logits_and_serve_gate: PIE_MAC_AUTH_TOKEN_FILE unset"
        );
        return;
    };
    let token_path = PathBuf::from(&token_file_str);
    let cuda_zt = resolve_cuda_zt().expect("missing Qwen3-0.6B CUDA .zt artifact");
    let token = std::fs::read_to_string(&token_path)
        .expect("read auth token file")
        .trim()
        .to_string();

    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Solo CUDA baseline (P=1) -> teacher tokens + full-vocab logits.
    let (teacher_tokens, cuda_logits) = {
        let (_p0, p0_addr) = spawn_shard(
            &tmp.path().join("solo-cuda"),
            &token_path,
            "cuda",
            Some("cuda:0"),
            None,
            "solo CUDA",
        );
        let mut s = Shard::connect(&p0_addr.to_string(), RemoteConnectConfig::new(token.clone()))
            .expect("connect solo CUDA");
        let loaded = s
            .load(build_load_req(
                &cuda_zt,
                poem::Platform::Cuda,
                cuda_residency(),
            ))
            .expect("load solo CUDA");
        run_teacher_forced(&mut s, &loaded, None)
    };

    // 2. Solo remote Metal baseline (P=1 on Mac) -> cross-backend reference logits.
    let (_metal_gen, metal_logits) = {
        let mut s = Shard::connect(&mac_addr, RemoteConnectConfig::new(token.clone()))
            .expect("connect remote Metal shard for P=1 baseline");
        assert_eq!(s.kind(), "metal", "remote shard must be metal");
        let loaded = s
            .load(build_load_req(
                &cuda_zt,
                poem::Platform::Metal,
                metal_residency(),
            ))
            .expect("load solo Metal");
        run_teacher_forced(&mut s, &loaded, Some(&teacher_tokens))
    };
    // Give a single-session remote `pie shard` a moment to recycle if configured with
    // short `ABORT_GRACE` respawn between independent gate phases.
    std::thread::sleep(Duration::from_millis(800));

    // 3. Cross-host Heterogeneous PP=2: Stage 0 = Linux CUDA, Stage 1 = Mac Metal.
    let (hetero_logits, per_stage_live) = {
        let bind_addr: SocketAddr = std::env::var("PIE_PP_COMM_BIND")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| SocketAddr::from((Ipv4Addr::LOCALHOST, 19200)));
        let adv_addr: String = std::env::var("PIE_PP_COMM_ADVERTISE")
            .unwrap_or_else(|_| bind_addr.to_string());

        let policy = HandshakePolicy::open_loopback(CommId(100), 2)
            .with_shared_secret("shard-auth", token.clone());
        let coord = HostCoordinator::bind_tcp(bind_addr, policy, None)
            .unwrap_or_else(|e| panic!("bind PP HostCoordinator on {bind_addr}: {e}"));
        let TransportAddr::Tcp(_) = coord.addr() else {
            unreachable!();
        };

        let (p0, p0_addr) = spawn_shard(
            &tmp.path().join("pp-cuda"),
            &token_path,
            "cuda",
            Some("cuda:0"),
            None,
            "PP CUDA s0",
        );
        let s0 = Shard::connect(&p0_addr.to_string(), RemoteConnectConfig::new(token.clone()))
            .expect("connect PP CUDA s0");
        let s1 = Shard::connect(&mac_addr, RemoteConnectConfig::new(token.clone()))
            .expect("connect remote Metal shard for PP=2 stage 1");
        assert_eq!(s1.kind(), "metal");

        let mesh = MeshPlan::new(2, 1, 1);
        let base_cuda = build_load_req(&cuda_zt, poem::Platform::Cuda, cuda_residency());
        let base_metal = build_load_req(&cuda_zt, poem::Platform::Metal, metal_residency());
        let proj_cuda = project_all_stages(&base_cuda.trace, &mesh).expect("project cuda");
        let proj_metal = project_all_stages(&base_metal.trace, &mesh).expect("project metal");
        let ps0 = proj_cuda.iter().find(|p| p.stage.pp_stage == 0).unwrap();
        let ps1 = proj_metal.iter().find(|p| p.stage.pp_stage == 1).unwrap();

        let auth = CommAuth::SharedSecret {
            token_id: "shard-auth".into(),
        };
        let mut req0 = base_cuda;
        req0.trace = ps0.trace.clone();
        let mut req1 = base_metal;
        req1.trace = ps1.trace.clone();

        let make_comm = |rank: u32| CommConfig {
            channels: vec![CommChannelConfig {
                id: CommId(100),
                kind: CommGroupKind::PpEdge {
                    src_stage: 0,
                    dst_stage: 1,
                },
                transport: CommTransportKind::Tcp,
                world_size: 2,
                local_rank: rank,
                peers: vec![PeerEndpoint {
                    rank: 1 - rank,
                    node_id: "coord".into(),
                    address: adv_addr.clone(),
                    device_ordinal: None,
                }],
                auth: auth.clone(),
            }],
        };

        let mut plans = BTreeMap::new();
        plans.insert(
            0,
            ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord {
                    dp_rank: 0,
                    ep_rank: 0,
                    ep_size: 1,
                    pp_stage: 0,
                    pp_size: 2,
                    tp_rank: 0,
                    tp_size: 1,
                },
                request: req0,
                comm: make_comm(0),
                global_analysis: None,
            },
        );
        plans.insert(
            1,
            ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord {
                    dp_rank: 0,
                    ep_rank: 0,
                    ep_size: 1,
                    pp_stage: 1,
                    pp_size: 2,
                    tp_rank: 0,
                    tp_size: 1,
                },
                request: req1,
                comm: make_comm(1),
                global_analysis: None,
            },
        );

        let group_plan = ShardGroupPlan {
            replica_id: 0,
            mesh: MeshDims {
                dp: 1,
                ep: 1,
                pp: 2,
                tp: 1,
            },
            stages: vec![
                StageAssignment {
                    pp_stage: 0,
                    tp_size: 1,
                    layer_start: ps0.stage.layer_start,
                    layer_end: ps0.stage.layer_end,
                    shard_ids: vec![0],
                    backend_kind: "cuda".into(),
                },
                StageAssignment {
                    pp_stage: 1,
                    tp_size: 1,
                    layer_start: ps1.stage.layer_start,
                    layer_end: ps1.stage.layer_end,
                    shard_ids: vec![1],
                    backend_kind: "metal".into(),
                },
            ],
            wave_depth: 2,
            comm: CommConfig::default(),
        };
        let mut shards = BTreeMap::new();
        shards.insert(0, s0);
        shards.insert(1, s1);
        let mut group =
            ShardGroup::open(&group_plan, plans, shards).expect("open CUDA+Metal PP=2");
        group.attach_comm_coordinators(vec![coord]);
        let loaded = group.loaded().expect("group loaded").clone();
        let (_gen, logits) = run_teacher_forced(&mut group, &loaded, Some(&teacher_tokens));
        let per = group.per_shard_live().expect("per_shard_live");
        drop(group);
        drop(p0);
        (logits, per)
    };

    let steps = cuda_logits.len();
    let baseline_rmses: Vec<f64> = (0..steps)
        .map(|i| rel_rmse(&cuda_logits[i], &metal_logits[i]))
        .collect();
    let hetero_vs_cuda: Vec<f64> = (0..steps)
        .map(|i| rel_rmse(&cuda_logits[i], &hetero_logits[i]))
        .collect();
    let hetero_vs_metal: Vec<f64> = (0..steps)
        .map(|i| rel_rmse(&metal_logits[i], &hetero_logits[i]))
        .collect();
    let max_base = baseline_rmses.iter().copied().fold(0.0f64, f64::max);
    let max_hc = hetero_vs_cuda.iter().copied().fold(0.0f64, f64::max);
    let mean_hc = hetero_vs_cuda.iter().sum::<f64>() / steps as f64;
    let max_hm = hetero_vs_metal.iter().copied().fold(0.0f64, f64::max);
    let argmax_hc = (0..steps)
        .filter(|&i| argmax(&cuda_logits[i]) == argmax(&hetero_logits[i]))
        .count();

    eprintln!(
        "M4 Mac(Metal)<->Linux(CUDA) PP=2 teacher-forced logits (Qwen3-0.6B, 16p+{DECODE_STEPS}d):"
    );
    eprintln!("  cross-backend baseline (CUDA P=1 vs Metal P=1): max_rel_rmse={max_base:.6}");
    eprintln!(
        "  hetero PP=2 vs CUDA P=1 : mean_rel_rmse={mean_hc:.6}, max_rel_rmse={max_hc:.6}, argmax_match={argmax_hc}/{steps}"
    );
    eprintln!("  hetero PP=2 vs Metal P=1: max_rel_rmse={max_hm:.6}");

    for (sid, (kind, tallies)) in &per_stage_live {
        let get = |k: &str| {
            tallies
                .iter()
                .find(|(name, _)| name == k)
                .map_or(0, |(_, v)| *v)
        };
        eprintln!(
            "  stage shard_id={sid} ({kind}): unrecorded={} eager={} compiled={} built_in_fire={}",
            get("unrecorded"),
            get("eager"),
            get("compiled"),
            get("built_in_fire"),
        );
        assert_eq!(
            get("unrecorded"),
            0,
            "stage {sid} ({kind}) had unrecorded fires"
        );
        assert_eq!(get("eager"), 0, "stage {sid} ({kind}) had eager fires");
        assert_eq!(
            get("compiled"),
            0,
            "stage {sid} ({kind}) compiled in fire"
        );
        assert_eq!(
            get("built_in_fire"),
            0,
            "stage {sid} ({kind}) built in fire"
        );
    }

    let bound = (max_base * 1.5).max(2e-2);
    assert!(
        max_hc <= bound,
        "CUDA+Metal hetero PP=2 vs CUDA exceeded tolerance: max_hc={max_hc:.6} > bound={bound:.6} (baseline={max_base:.6})"
    );
    assert!(
        max_hm <= bound,
        "CUDA+Metal hetero PP=2 vs Metal exceeded tolerance: max_hm={max_hm:.6} > bound={bound:.6} (baseline={max_base:.6})"
    );
    assert!(
        argmax_hc >= steps.saturating_sub(1),
        "CUDA+Metal hetero PP=2 argmax agreement too low: {argmax_hc}/{steps}"
    );

    // 4. End-to-end `pie serve --engine cuda --pp-shards local,<mac>` HTTP gate.
    std::thread::sleep(Duration::from_millis(800));
    let serve_addr = free_loopback_addr();
    let serve_home = tmp.path().join("serve-home");
    std::fs::create_dir_all(&serve_home).unwrap();
    let mut serve_cmd = Command::new(pie_bin());
    serve_cmd
        .args([
            "serve",
            &cuda_zt.display().to_string(),
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--pp-shards",
            &format!("local,{mac_addr}"),
            "--auth-token-file",
            &token_file_str,
            "--budget-device",
            "8589934592",
            "--no-measure",
            "--listen",
            &serve_addr.to_string(),
        ])
        .env("PIE_HOME", &serve_home);
    let mut serve_proc = ProcessGuard::spawn_and_wait(
        &mut serve_cmd,
        "Server ready",
        "hetero CUDA+Metal pie serve",
        Duration::from_secs(120),
    );
    let (toks, txt) = post_chat_completion(
        serve_addr,
        "What is the capital of France? Answer in one short sentence.",
        32,
    )
    .unwrap_or_else(|err| {
        serve_proc.stop_graceful(Duration::from_secs(10));
        let snap = serve_proc.logs_stripped();
        panic!("M4 pie serve HTTP failed: {err}\n--- pie serve logs ---\n{snap}");
    });
    eprintln!("M4 pie serve CUDA+Metal HTTP response: toks={toks} text={txt:?}");
    assert!(toks >= 8 && !txt.trim().is_empty(), "empty HTTP response");

    serve_proc.stop_graceful(Duration::from_secs(10));
    let snap = serve_proc.logs_stripped();
    let tally_lines = assert_live_tallies(
        &snap,
        &[("shard_id=0", "cuda"), ("shard_id=1", "metal")],
        false,
    );
    eprintln!("M4 pie serve live tallies:\n{}", tally_lines.join("\n"));
}
